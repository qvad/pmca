"""File manager — read/write files in the project workspace."""

from __future__ import annotations

import os
from pathlib import Path

from pmca.utils.logger import get_logger

log = get_logger("workspace.files")


class FileManager:
    """Manages reading and writing files within the project workspace."""

    def __init__(self, workspace_path: Path) -> None:
        self._workspace = workspace_path
        self._workspace.mkdir(parents=True, exist_ok=True)

    @property
    def workspace_path(self) -> Path:
        return self._workspace

    def resolve(self, relative_path: str) -> Path:
        """Resolve a relative path within the workspace."""
        resolved = (self._workspace / relative_path).resolve()
        # Prevent path traversal — use relative_to() which raises ValueError on escape
        try:
            resolved.relative_to(self._workspace.resolve())
        except ValueError:
            raise ValueError(f"Path traversal detected: {relative_path}")
        return resolved

    def write_file(self, relative_path: str, content: str) -> Path:
        """Write content to a file in the workspace."""
        full_path = self.resolve(relative_path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content)
        # Auto-create __init__.py in src/ and tests/ so they are importable packages
        for pkg_dir in ("src", "tests"):
            pkg_path = self._workspace / pkg_dir
            init_path = pkg_path / "__init__.py"
            if pkg_path.is_dir() and not pkg_path.is_symlink() and not init_path.is_symlink() and not init_path.exists():
                init_path.write_text("")
        log.info(f"Wrote {len(content)} chars to {relative_path}")
        return full_path

    def delete_file(self, relative_path: str) -> None:
        """Delete a file from the workspace. No-op if the file does not exist."""
        full_path = self.resolve(relative_path)
        if full_path.exists():
            full_path.unlink()
            log.debug(f"Deleted {relative_path}")

    def read_file(self, relative_path: str) -> str:
        """Read content from a file in the workspace."""
        full_path = self.resolve(relative_path)
        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {relative_path}")
        return full_path.read_text()

    def file_exists(self, relative_path: str) -> bool:
        """Check if a file exists in the workspace."""
        try:
            return self.resolve(relative_path).exists()
        except ValueError:
            return False

    _SOURCE_EXTENSIONS: frozenset[str] = frozenset({
        ".py", ".go", ".ts", ".js", ".rs", ".java", ".kt",
        ".cs", ".cpp", ".c", ".h", ".rb", ".php", ".swift",
        ".scala", ".ex", ".exs",
    })

    def list_files(self, pattern: str = "**/*") -> list[str]:
        """List source files matching a glob pattern in the workspace.

        When the default pattern is used, only files with known source
        extensions are returned so generated binaries / __pycache__ etc.
        are excluded.  Pass an explicit pattern to override this behaviour.
        """
        matches = sorted(self._workspace.glob(pattern))
        if pattern == "**/*":
            matches = [
                p for p in matches
                if p.is_file() and p.suffix in self._SOURCE_EXTENSIONS
                and "__pycache__" not in p.parts
            ]
        else:
            matches = [p for p in matches if p.is_file()]
        return [str(p.relative_to(self._workspace)) for p in matches]

    def get_project_structure(self) -> str:
        """Get a tree-like view of the workspace."""
        lines: list[str] = []
        for root, dirs, files in os.walk(self._workspace):
            root_path = Path(root)
            level = len(root_path.relative_to(self._workspace).parts)
            indent = "  " * level
            dir_name = root_path.name
            lines.append(f"{indent}{dir_name}/")
            sub_indent = "  " * (level + 1)
            for f in sorted(files):
                lines.append(f"{sub_indent}{f}")
            # Skip hidden directories
            dirs[:] = [d for d in sorted(dirs) if not d.startswith(".")]
        return "\n".join(lines)

    def read_multiple(self, paths: list[str]) -> dict[str, str]:
        """Read multiple files, returning path->content dict."""
        result: dict[str, str] = {}
        for p in paths:
            try:
                result[p] = self.read_file(p)
            except FileNotFoundError:
                log.warning(f"File not found: {p}")
        return result
