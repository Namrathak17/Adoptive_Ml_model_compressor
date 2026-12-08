import os
import io
import zipfile
import ast
import pickletools
from pathlib import Path
from typing import List, Tuple
from fastapi import HTTPException
from backend.app.core.config import (
    MAX_UNCOMPRESSED_SIZE_BYTES,
    MAX_FILE_COUNT,
    MAX_COMPRESSION_RATIO,
)

class SecurityError(HTTPException):
    def __init__(self, detail: str, status_code: int = 400):
        super().__init__(status_code=status_code, detail=detail)

def validate_and_extract_zip(
    zip_path: Path,
    extract_to: Path,
    max_file_count: int = MAX_FILE_COUNT,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_SIZE_BYTES,
) -> List[Path]:
    """
    Safely validates and extracts a ZIP archive.
    Protects against:
    - Zip Slip / Path Traversal (e.g. ../../../etc/passwd or C:\\)
    - Zip Bombs (uncompressed size limit, file count limit, abnormal compression ratio)
    - Symlinks / Hardlinks / Device files
    """
    if not zipfile.is_zipfile(zip_path):
        raise SecurityError("The uploaded file is not a valid ZIP archive.")

    extracted_files: List[Path] = []
    total_uncompressed_size = 0
    file_count = 0
    archive_size = max(1, zip_path.stat().st_size)

    with zipfile.ZipFile(zip_path, 'r') as zf:
        infolist = zf.infolist()
        if len(infolist) > max_file_count:
            raise SecurityError(
                f"ZIP contains {len(infolist)} entries, exceeding the maximum allowed ({max_file_count})."
            )

        for member in infolist:
            file_count += 1
            filename = member.filename

            # 1. Reject null bytes and path traversal patterns
            if "\x00" in filename:
                raise SecurityError(f"Null byte detected in ZIP member: {filename}")
            
            # Normalize and check for absolute path or path traversal
            # Windows drive letters or root slashes
            if filename.startswith("/") or filename.startswith("\\") or (len(filename) > 1 and filename[1] == ":"):
                raise SecurityError(f"Absolute paths in ZIP archive are prohibited: {filename}")

            parts = Path(filename).parts
            if ".." in parts:
                raise SecurityError(f"Path traversal ('..') detected in ZIP member: {filename}")

            # 2. Check uncompressed size & zip bomb metrics
            total_uncompressed_size += member.file_size
            if total_uncompressed_size > max_uncompressed_bytes:
                raise SecurityError(
                    f"ZIP uncompressed content exceeds the maximum size limit of "
                    f"{max_uncompressed_bytes // (1024*1024)} MB."
                )

        # Check overall compression ratio
        ratio = total_uncompressed_size / archive_size
        if ratio > MAX_COMPRESSION_RATIO and total_uncompressed_size > 50 * 1024 * 1024:
            raise SecurityError(
                f"Abnormal compression ratio ({ratio:.1f}x) detected. Extraction aborted for security."
            )

        # Safe extraction
        extract_to.mkdir(parents=True, exist_ok=True)
        resolved_target = extract_to.resolve()

        for member in infolist:
            destination = (extract_to / member.filename).resolve()
            # Verify destination is strictly inside extract_to
            try:
                destination.relative_to(resolved_target)
            except ValueError:
                raise SecurityError(f"Invalid ZIP entry resolves outside target directory: {member.filename}")

            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as source, open(destination, "wb") as target:
                    # Stream copy in 64KB chunks
                    while chunk := source.read(65536):
                        target.write(chunk)
                extracted_files.append(destination)

    return extracted_files

def audit_python_code_safety(file_path: Path) -> Tuple[bool, str]:
    """
    Statically analyzes Python code (AST check) to forbid dangerous operations:
    - subprocess, os.system, eval, exec, socket, requests, urllib, __import__, ctypes, etc.
    Used for safe loading of custom PyTorch architecture definitions.
    """
    DANGEROUS_CALLS = {
        "eval", "exec", "compile", "__import__", "open", "input",
        "system", "popen", "spawn", "fork", "subprocess", "socket", "urllib",
        "requests", "httpx", "shutil", "builtins"
    }
    DANGEROUS_MODULES = {
        "os", "sys", "subprocess", "socket", "urllib", "requests", "http",
        "ctypes", "winreg", "webbrowser", "ftplib", "smtplib", "xmlrpc"
    }

    try:
        source_code = file_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source_code, filename=str(file_path))
    except Exception as e:
        return False, f"Failed to parse Python code: {str(e)}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in DANGEROUS_MODULES:
                    return False, f"Prohibited module import in model definition: '{alias.name}'"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_pkg = node.module.split(".")[0]
                if root_pkg in DANGEROUS_MODULES:
                    return False, f"Prohibited module import from: '{node.module}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in DANGEROUS_CALLS:
                    return False, f"Prohibited function call: '{node.func.id}'"
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in DANGEROUS_CALLS:
                    return False, f"Prohibited method invocation: '{node.func.attr}'"

    return True, "Code passed security audit."


def audit_pytorch_pickle_safety(model_path: Path) -> Tuple[bool, str]:
    """
    Inspects PyTorch checkpoint pickle opcodes using pickletools.genops BEFORE
    non-weights_only deserialization to block arbitrary code execution payloads
    (e.g., os.system, subprocess, builtins.eval, posix.system, socket).
    """
    FORBIDDEN_GLOBALS = {
        "os", "posix", "nt", "subprocess", "builtins.eval", "builtins.exec",
        "builtins.__import__", "builtins.compile", "builtins.open", "socket",
        "urllib", "requests", "http", "ctypes", "webbrowser", "shutil", "sys",
        "commands", "pty", "importlib",
    }

    def _scan_pickle_bytes(pkl_data: bytes) -> Tuple[bool, str]:
        try:
            last_str_stack: List[str] = []
            for opcode, arg, _ in pickletools.genops(pkl_data):
                if opcode.name in {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"} and isinstance(arg, str):
                    last_str_stack.append(arg)
                    if len(last_str_stack) > 4:
                        last_str_stack.pop(0)
                elif opcode.name in {"GLOBAL", "INST"} and isinstance(arg, str):
                    mod_cls = arg.replace(" ", ".")
                    root_mod = mod_cls.split(".")[0]
                    if root_mod in FORBIDDEN_GLOBALS or mod_cls in FORBIDDEN_GLOBALS:
                        return False, f"Blocked unsafe pickle global reference: '{mod_cls}'"
                elif opcode.name == "STACK_GLOBAL" and len(last_str_stack) >= 2:
                    mod_name = last_str_stack[-2]
                    cls_name = last_str_stack[-1]
                    full_name = f"{mod_name}.{cls_name}"
                    root_mod = mod_name.split(".")[0]
                    if root_mod in FORBIDDEN_GLOBALS or full_name in FORBIDDEN_GLOBALS:
                        return False, f"Blocked unsafe pickle STACK_GLOBAL reference: '{full_name}'"
            return True, "Pickle stream passed opcode safety inspection."
        except Exception as e:
            return False, f"Corrupted or unreadable pickle stream: {str(e)}"

    try:
        if zipfile.is_zipfile(model_path):
            with zipfile.ZipFile(model_path, "r") as zf:
                pkl_names = [n for n in zf.namelist() if n.endswith("data.pkl") or n.endswith(".pkl")]
                if not pkl_names:
                    return True, "No pickle stream inside archive (safe TorchScript/Zip container)."
                for name in pkl_names:
                    pkl_bytes = zf.read(name)
                    ok, msg = _scan_pickle_bytes(pkl_bytes)
                    if not ok:
                        return False, msg
            return True, "Archive pickle streams passed safety audit."
        else:
            raw = model_path.read_bytes()
            return _scan_pickle_bytes(raw)
    except Exception as e:
        return False, f"Failed to audit PyTorch file: {str(e)}"

