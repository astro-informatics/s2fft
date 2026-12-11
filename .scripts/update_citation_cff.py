"""Update citation file from contributors list or check if fill will be updated."""

import argparse
import difflib
from pathlib import Path

import json
import yaml


def extract_cff_fields(person):
    cff_person = {}
    if "name" not in person:
        raise ValueError(f"Entry is missing key '{name}'")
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


def strip_and_filter_contributors(contributors):
    return [
        extract_cff_fields(contributor)
        for contributor in contributors
        if "code" in contributor.get("contributions", ())
    ]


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
    print(args.contributors_file_path)
    assert args.contributors_file_path.exists()
    with open(args.contributors_file_path, "r") as f:
        contributors = json.load(f)["contributors"]
    assert args.citation_file_path.exists()
    with open(args.citation_file_path, "r") as f:
        citation = yaml.safe_load(f)
        f.seek(0)
        original_citation_lines = f.readlines()
    current_author_usernames = [a["alias"].lower() for a in citation["authors"] if "alias" in a]
    new_authors = [a for a in strip_and_filter_contributors(contributors) if a["alias"].lower() not in current_author_usernames]
    citation["authors"] += new_authors
    comment = (
        "# Author list automatically generated from .allcontributorsrc by running\n"
        "#     python .scripts/update_citation.py\n"
        "# Any manual updates to author list here may be overwritten\n"
    )
    yaml_string = yaml.dump(citation, sort_keys=False, allow_unicode=True, indent=2)
    updated_citation_lines = (comment + yaml_string).splitlines(keepends=True)
    if args.check:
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
            f.writelines(updated_citation_lines)
