"""Update citation file from contributors list or check if fill will be updated."""

import argparse
import difflib
import json
from pathlib import Path

import yaml


def extract_cff_fields(person):
    """Extract data for cff file from contributors list."""
    cff_person = {}
    if "name" not in person:
        raise ValueError("Entry is missing key 'name'")
    cff_person["given-names"] = " ".join(person["name"].strip().split(" ")[:-1])
    cff_person["family-names"] = person["name"].strip().split(" ")[-1]

    # Required keys
    for cff_key, key in [
        ("alias", "login"),
    ]:
        if key not in person:
            raise ValueError(f"Entry for '{person['name']}' is missing key '{key}'")
        cff_person[cff_key] = person[key]

    # Optional keys
    for cff_key, key in [
        ("website", "profile"),
    ]:
        if key in person:
            cff_person[cff_key] = person[key]

    return cff_person


def parse_and_convert_contributors(contributors):
    """Parse all contributors."""
    return [
        extract_cff_fields(contributor)
        for contributor in contributors
        if "code" in contributor.get("contributions", ())
    ]


def generate_new_cff(contributors_file_path, citation_file_path):
    """Generate new yaml string."""
    assert contributors_file_path.exists()
    with open(contributors_file_path) as f:
        contributors = json.load(f)["contributors"]
    assert citation_file_path.exists()
    with open(citation_file_path) as f:
        citation = yaml.safe_load(f)
    current_author_usernames = [
        a["alias"].lower() for a in citation["authors"] if "alias" in a
    ]
    new_authors = [
        a
        for a in parse_and_convert_contributors(contributors)
        if a["alias"].lower() not in current_author_usernames
    ]
    citation["authors"] += new_authors
    comment = (
        "# Author list automatically generated from .allcontributorsrc by running\n"
        "#     python .scripts/update_citation.py\n"
        "# Any manual updates to author list here may be overwritten\n"
    )
    return comment + yaml.dump(citation, sort_keys=False, allow_unicode=True, indent=2)


if __name__ == "__main__":
    root_directory = Path(__file__).parent.parent
    parser = argparse.ArgumentParser(
        description="Update author list in citation file format (CFF) file"
    )
    parser.add_argument(
        "--contributors-file-path",
        type=Path,
        default=root_directory / ".all-contributorsrc",
        help="Path to JSON file defining contributors data",
    )
    parser.add_argument(
        "--citation-file-path",
        type=Path,
        default=root_directory / "CITATION.cff",
        help="Path to existing citation file to update",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Whether to check if citation file will be updated without modifying file "
            "and raise an error if so."
        ),
    )

    args = parser.parse_args()
    yaml_string = generate_new_cff(args.contributors_file_path, args.citation_file_path)

    if args.check:
        updated_citation_lines = yaml_string.splitlines(keepends=True)
        with open(args.citation_file_path) as f:
            original_citation_lines = f.readlines()
        citation_diff = "".join(
            difflib.unified_diff(
                original_citation_lines,
                updated_citation_lines,
                fromfile=f"original ({args.citation_file_path})",
                tofile="updated",
            )
        )
        if citation_diff != "":
            raise RuntimeError(
                f"Citation file at {args.citation_file_path} would be updated:\n\n"
                + citation_diff
                + f"\nRe-run script {__file__} to update."
            )
    else:
        with open(args.citation_file_path, "w") as f:
            f.write(yaml_string)
