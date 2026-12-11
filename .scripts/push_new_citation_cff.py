"""Update citation file from contributors list and push changes to Github."""

import sys
from pathlib import Path

import github
from update_citation_cff import generate_new_cff

access_key = sys.argv[-1]

git = github.Github(auth=github.Auth.Token(access_key))

branch_name = "mscroggs/testing"  # TODO: change to main

repo = git.get_repo("astro-informatics/s2fft")
branch = repo.get_branch(branch_name)
ref = repo.get_git_ref(f"heads/{branch_name}")
base_tree = repo.get_git_tree(branch.commit.sha)

old_citation_file = repo.get_contents("CITATION.cff", branch.commit.sha)
old_contents = old_citation_file.decoded_content.decode("utf8").strip()

root_directory = Path(__file__).parent.parent
new_contents = generate_new_cff(
    root_directory / ".all-contributorsrc", root_directory / "CITATION.cff"
)

if old_contents == new_contents:
    raise RuntimeError(
        "No changes to the citation file were generated. Cannot push empty changes."
    )

repo.update_file(
    "CITATION.cff",
    "Update CITATION.cff",
    new_contents,
    sha=old_citation_file.sha,
    branch=branch_name,
)
