"""Update citation file from contributors list and push changes to Github."""

import sys
from datetime import datetime
from pathlib import Path

import github
from update_citation_cff import generate_new_cff

access_key = sys.argv[-1]

git = github.Github(auth=github.Auth.Token(access_key))

branch_name = "main"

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

date = datetime.now().strftime("%Y-%m-%d")
new_branch_name = f"citation.cff-{date}"
repo.create_git_ref(ref=f"refs/heads/{new_branch_name}", sha=branch.commit.sha)

repo.update_file(
    "CITATION.cff",
    "Update CITATION.cff",
    new_contents,
    sha=old_citation_file.sha,
    branch=new_branch_name,
)
repo.create_pull(
    title="Update CITATION.cff",
    body="This is an automatically generated pull-request which synchronises updates to contributor data in `.all-contributorsrc` to the repository `CITATION.cff` file.",
    base="main",
    head=new_branch_name,
)
