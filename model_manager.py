
import os
import sys
import tarfile
import subprocess
import requests
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse

import torch


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

MODELS = ROOT / "models"
VENDOR = ROOT / "vendor_patchcore"
ARCHIVE = ROOT / "patchcore_mvtec_models.tar.gz"

REPO_URL = "https://github.com/aqeeelmirza/patchcore.git"

# Original SharePoint sharing URL.
# Set PATCHCORE_MODEL_URL in CMD if you have a working direct link.
MODEL_URL = os.getenv(
    "PATCHCORE_MODEL_URL",
    "https://univr-my.sharepoint.com/:u:/g/personal/"
    "muhammad_aqeel_univr_it/"
    "IQCvi-G3A_B7TJq_QZmvWiiIAVDLLSmYwefUNGqJXCVM1h4?e=DU3l2r"
)

# MVTec AD categories supported by the pretrained models.
CATEGORIES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
]

# Expected files inside each pretrained category directory.
REQUIRED_MODEL_FILES = [
    "patchcore_params.pkl",
    "nnscorer_search_index.faiss",
]

MIN_ARCHIVE_SIZE = 100_000

# Prevent repeated model initialization.
# app.py supplies the cache and lock to get_model().
MODEL_CACHE = {}


# ============================================================
# ARCHIVE VALIDATION
# ============================================================

def is_valid_gzip_archive(path):
    """
    Validate that a file is a real gzip-compressed tar archive
    rather than an HTML page or an incomplete download.
    """

    path = Path(path)

    if not path.exists():
        return False

    if path.stat().st_size < MIN_ARCHIVE_SIZE:
        return False

    try:
        with open(path, "rb") as f:
            magic = f.read(2)

        # GZIP magic bytes.
        if magic != b"\x1f\x8b":
            return False

        with tarfile.open(path, "r:gz") as tar:
            members = tar.getnames()

            if not members:
                return False

            # Confirm that at least one expected model file exists.
            expected_found = any(
                name.replace("\\", "/").endswith(
                    "mvtec_bottle/patchcore_params.pkl"
                )
                for name in members
            )

            return expected_found

    except (tarfile.TarError, OSError, EOFError):
        return False


def validate_archive_or_raise(path):
    """
    Validate archive and provide a readable error message.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Pretrained archive not found: {path}"
        )

    size = path.stat().st_size

    if size < MIN_ARCHIVE_SIZE:
        raise RuntimeError(
            f"Archive is too small: {size:,} bytes.\n"
            "It may be an HTML response instead of model weights."
        )

    with open(path, "rb") as f:
        header = f.read(100)

    if not header.startswith(b"\x1f\x8b"):
        preview = header[:60]

        if b"<html" in header.lower() or b"<!doctype" in header.lower():
            raise RuntimeError(
                "The downloaded file is HTML, not a model archive.\n"
                f"File: {path}\n"
                f"First bytes: {preview!r}\n"
                "The SharePoint URL is returning a webpage."
            )

        raise RuntimeError(
            "The file does not have a valid GZIP header.\n"
            f"File: {path}\n"
            f"First bytes: {preview!r}"
        )

    try:
        with tarfile.open(path, "r:gz") as tar:
            names = tar.getnames()

    except tarfile.TarError as exc:
        raise RuntimeError(
            f"Archive is corrupted or incomplete: {exc}"
        ) from exc

    if not names:
        raise RuntimeError("The archive contains no files.")

    required = "mvtec_bottle/patchcore_params.pkl"

    if not any(name.replace("\\", "/").endswith(required) for name in names):
        raise RuntimeError(
            "The archive does not contain the expected PatchCore model.\n"
            "Expected: models/mvtec_bottle/patchcore_params.pkl"
        )


# ============================================================
# SHAREPOINT URL HANDLING
# ============================================================

def build_download_urls(url):
    """
    Generate candidate direct-download URLs.

    SharePoint sharing URLs sometimes return HTML preview pages.
    Adding download=1 may request the underlying file, but this
    is not guaranteed for every sharing configuration.
    """

    urls = [url]

    parsed = urlparse(url)
    query = parse_qs(parsed.query)

    query["download"] = ["1"]

    direct_url = urlunparse(
        parsed._replace(query=urlencode(query, doseq=True))
    )

    if direct_url not in urls:
        urls.append(direct_url)

    return urls


# ============================================================
# DOWNLOAD PRETRAINED MODEL ARCHIVE
# ============================================================

def download_archive():
    """
    Download pretrained PatchCore models.

    The download is first written to a temporary file.
    It is validated before replacing the final archive.
    """

    urls = build_download_urls(MODEL_URL)

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/131.0 Safari/537.36"
        ),
        "Accept": (
            "application/gzip, application/x-gzip, "
            "application/octet-stream, */*"
        ),
    }

    last_error = None

    for index, url in enumerate(urls, start=1):

        print(f"\nAttempting model archive download ({index}/{len(urls)})")
        print("URL:", url)

        try:
            with requests.get(
                url,
                headers=headers,
                stream=True,
                timeout=(30, 300),
                allow_redirects=True,
            ) as response:

                response.raise_for_status()

                content_type = response.headers.get(
                    "Content-Type", ""
                ).lower()

                print("HTTP status:", response.status_code)
                print("Content type:", content_type)
                print("Final URL:", response.url)

                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    delete=False,
                    dir=ROOT,
                    suffix=".download",
                ) as temp_file:

                    temp_path = Path(temp_file.name)

                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):
                        if chunk:
                            temp_file.write(chunk)

            # Validate before replacing the final archive.
            if not is_valid_gzip_archive(temp_path):
                with open(temp_path, "rb") as f:
                    preview = f.read(150)

                temp_path.unlink(missing_ok=True)

                print("Response is not a valid model archive.")
                print("Response preview:", preview)

                last_error = RuntimeError(
                    "Server returned HTML or invalid archive data."
                )
                continue

            shutil.move(str(temp_path), str(ARCHIVE))

            print("\nPretrained model archive downloaded successfully.")
            print("Archive size:", f"{ARCHIVE.stat().st_size:,}", "bytes")

            return

        except Exception as exc:
            last_error = exc
            print("Download attempt failed:", exc)

    raise RuntimeError(
        "\nCould not download a valid pretrained PatchCore archive.\n\n"
        "The configured SharePoint URL is returning HTML instead "
        "of the model file.\n\n"
        "Please download patchcore_mvtec_models.tar.gz manually "
        "using a working authorized download link and place it here:\n"
        f"{ARCHIVE}\n\n"
        "Then run python app.py again.\n"
        f"Last error: {last_error}"
    )


# ============================================================
# SAFE ARCHIVE EXTRACTION
# ============================================================

def safe_extract_archive(archive_path, destination):
    """
    Safely extract archive contents while blocking path traversal.
    """

    archive_path = Path(archive_path)
    destination = Path(destination).resolve()

    with tarfile.open(archive_path, "r:gz") as tar:

        members = tar.getmembers()

        # Validate all paths before extracting anything.
        for member in members:

            member_path = Path(member.name)

            if member_path.is_absolute():
                raise RuntimeError(
                    f"Unsafe absolute archive path: {member.name}"
                )

            target = (destination / member.name).resolve()

            try:
                target.relative_to(destination)
            except ValueError:
                raise RuntimeError(
                    f"Unsafe archive path traversal: {member.name}"
                )

            if member.issym() or member.islnk():
                raise RuntimeError(
                    f"Archive links are not allowed: {member.name}"
                )

        tar.extractall(destination, members=members)


# ============================================================
# MODEL DIRECTORY VALIDATION
# ============================================================

def category_model_path(category):
    """
    Return the model directory for a category.
    """

    category = category.lower().strip()

    if category not in CATEGORIES:
        raise ValueError(
            f"Unsupported category: {category}\n"
            f"Available categories: {', '.join(CATEGORIES)}"
        )

    return MODELS / f"mvtec_{category}"


def model_files_exist(category):
    """
    Check whether all required files exist for one category.
    """

    folder = category_model_path(category)

    return all(
        (folder / filename).is_file()
        for filename in REQUIRED_MODEL_FILES
    )


def missing_model_categories():
    """
    Return categories that are missing pretrained model files.
    """

    return [
        category
        for category in CATEGORIES
        if not model_files_exist(category)
    ]


def validate_models():
    """
    Ensure all 15 pretrained category models are available.
    """

    missing = missing_model_categories()

    if missing:
        missing_text = ", ".join(missing)

        raise RuntimeError(
            "Pretrained PatchCore model files are missing.\n"
            f"Missing categories: {missing_text}\n\n"
            "Expected model files inside each category folder:\n"
            "  patchcore_params.pkl\n"
            "  nnscorer_search_index.faiss\n\n"
            "Please check the archive download and extraction."
        )

    print("All 15 pretrained category models are present.")


# ============================================================
# INITIALIZATION
# ============================================================

def ensure_models():
    """
    Clone PatchCore source and prepare pretrained category models.
    """

    # --------------------------------------------------------
    # Clone PatchCore source
    # --------------------------------------------------------

    if not (VENDOR / "src" / "patchcore").exists():

        print("Cloning PatchCore code...")

        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                REPO_URL,
                str(VENDOR),
            ],
            check=True,
        )

    # --------------------------------------------------------
    # Add PatchCore source to Python import path
    # --------------------------------------------------------

    patchcore_src = str(VENDOR / "src")

    if patchcore_src not in sys.path:
        sys.path.insert(0, patchcore_src)

    # --------------------------------------------------------
    # Check existing pretrained models
    # --------------------------------------------------------

    missing = missing_model_categories()

    if not missing:
        print("Pretrained models already exist.")
        validate_models()
        return

    # --------------------------------------------------------
    # Validate existing archive
    # --------------------------------------------------------

    if ARCHIVE.exists():

        print("Checking existing model archive...")

        try:
            validate_archive_or_raise(ARCHIVE)

        except Exception as exc:

            print("Existing archive is invalid:", exc)
            print("Removing invalid archive...")

            ARCHIVE.unlink(missing_ok=True)

    # --------------------------------------------------------
    # Download archive if missing
    # --------------------------------------------------------

    if not ARCHIVE.exists():

        print("Pretrained model archive is missing.")
        download_archive()

    # --------------------------------------------------------
    # Validate archive
    # --------------------------------------------------------

    print("Validating pretrained archive...")
    validate_archive_or_raise(ARCHIVE)

    # --------------------------------------------------------
    # Extract model files
    # --------------------------------------------------------

    print("Extracting pretrained PatchCore models...")

    safe_extract_archive(
        ARCHIVE,
        ROOT,
    )

    # --------------------------------------------------------
    # Verify expected model structure
    # --------------------------------------------------------

    validate_models()

    print("Pretrained category models ready.")


# ============================================================
# PATCHCORE MODEL LOADER
# ============================================================

def get_model(category, device, cache, lock):
    """
    Load and cache a PatchCore model for one category.

    Compatible with the app.py interface:
        get_model(category, device, cache, lock)
    """

    category = category.lower().strip()

    if category not in CATEGORIES:
        raise ValueError(
            f"Unsupported category: {category}"
        )

    patchcore_src = str(VENDOR / "src")

    if patchcore_src not in sys.path:
        sys.path.insert(0, patchcore_src)

    with lock:

        if category in cache:
            return cache[category]

        if not model_files_exist(category):
            raise FileNotFoundError(
                f"Pretrained model files missing for category: {category}\n"
                f"Expected directory: {category_model_path(category)}"
            )

        print("Loading PatchCore model:", category)

        import patchcore.common
        import patchcore.patchcore

        folder = category_model_path(category)

        model = patchcore.patchcore.PatchCore(device)

        model.load_from_path(
            str(folder),
            device=device,
            nn_method=patchcore.common.FaissNN(
                False,
                4,
            ),
        )

        model.eval()

        cache[category] = model

        print("Loaded model:", category)

        return model
