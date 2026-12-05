#!/usr/bin/env python3
"""Push envs/serving/TASK_STORE_README.md as the dataset's README.md.

The entries are pushed by tools/task_build.py --push, one directory each. The README is the one file in the
dataset that is not an entry, and it lives in the repo (not a scratch directory) so that what the dataset says
about itself is versioned with the code that makes the entries. Run after any change to it."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE.parent
sys.path.insert(0, str(ENV))
import task_store  # noqa: E402


def main():
    from huggingface_hub import HfApi
    src = ENV / "TASK_STORE_README.md"
    api = HfApi(token=task_store.token())
    api.upload_file(path_or_fileobj=str(src), path_in_repo="README.md", repo_id=task_store.REPO,
                    repo_type="dataset", commit_message="README: task store documentation")
    print(f"pushed {src.name} ({src.read_text().count(chr(10))} lines) to {task_store.REPO}/README.md")


if __name__ == "__main__":
    main()
