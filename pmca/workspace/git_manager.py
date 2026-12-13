"""Git manager — checkpoint and rollback for generated projects."""

from __future__ import annotations

from pathlib import Path

import git

from pmca.tasks.tree import TaskNode
from pmca.utils.logger import get_logger

log = get_logger("workspace.git")


class GitManager:
    """Manages git operations for workspace checkpointing."""

    def __init__(self, workspace_path: Path) -> None:
        self._workspace = workspace_path
        self._repo: git.Repo | None = None

    def init(self) -> None:
        """Initialize a git repo in the workspace if it doesn't exist."""
        self._workspace.mkdir(parents=True, exist_ok=True)
        git_dir = self._workspace / ".git"
        if git_dir.exists():
            self._repo = git.Repo(self._workspace)
            log.info("Using existing git repo")
        else:
            self._repo = git.Repo.init(self._workspace)
            # Create initial commit
            gitignore = self._workspace / ".gitignore"
            gitignore.write_text("__pycache__/\n*.pyc\n.pytest_cache/\n")
            self._repo.index.add([".gitignore"])
            self._repo.index.commit("Initial commit")
            log.info("Initialized new git repo")

    def checkpoint(self, task: TaskNode, message: str) -> str:
        """Commit current state and return commit hash."""
        if self._repo is None:
            self.init()
        assert self._repo is not None

        # Stage all changes
        self._repo.git.add(A=True)

        # Check if there are staged changes
        if not self._repo.index.diff("HEAD") and not self._repo.untracked_files:
            log.debug("No changes to commit")
            return self._repo.head.commit.hexsha

        commit_msg = f"[{task.status.value}] {task.title}: {message}"
        commit = self._repo.index.commit(commit_msg)
        log.info(f"Checkpoint: {commit.hexsha[:8]} — {commit_msg}")
        return commit.hexsha

    def rollback(self, commit_hash: str) -> None:
        """Rollback to a previous checkpoint."""
        if self._repo is None:
            raise RuntimeError("Git repo not initialized")

        log.info(f"Rolling back to {commit_hash[:8]}")
        self._repo.git.reset("--hard", commit_hash)

    def get_diff_since(self, commit_hash: str) -> str:
        """Get diff since a checkpoint for review context."""
        if self._repo is None:
            return ""
        try:
            return self._repo.git.diff(commit_hash, "--stat")
        except git.GitCommandError:
            return ""

    @property
    def current_hash(self) -> str | None:
        """Get the current HEAD commit hash."""
        if self._repo is None:
            return None
        try:
            return self._repo.head.commit.hexsha
        except ValueError:
            return None
