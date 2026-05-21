"""
Extract faulty/non-faulty methods from BugsInPy dataset with churn, complexity,
lines, and coupling metrics.

Coupling is computed using tree-sitter (same logic as hotspots.py), which
correctly handles class methods — unlike the ast-based version which silently
returned 0 for any indented method body.

Usage:
    python extract_bugsinpy_methods_v2.py <bugsinpy_projects_path> <output_csv>

Example:
    python extract_bugsinpy_methods_v2.py c:\\BugsInPy\\projects methods_data.csv
"""

import argparse
import os
import random
import re
import sys
import csv
import subprocess
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import lizard
from git import Repo
from git.exc import GitCommandError


NON_FAULTY_RATIO = 4


# ===========================
# COUPLING ANALYSIS (tree-sitter, Python only)
# ===========================
_PYTHON_TRIVIAL_FUNCS = {
    'len', 'str', 'int', 'float', 'bool', 'list', 'dict', 'set', 'tuple',
    'range', 'enumerate', 'zip', 'sorted', 'reversed', 'sum', 'min', 'max',
    'abs', 'round', 'print', 'isinstance', 'hasattr', 'getattr', 'setattr',
    'open', 'close', 'read', 'write', 'append', 'extend', 'pop', 'remove',
    'keys', 'values', 'items', 'split', 'join', 'strip', 'replace', 'format',
    'type', 'super', 'property', 'staticmethod', 'classmethod',
}

_python_parser = None


def _get_python_parser():
    global _python_parser
    if _python_parser is not None:
        return _python_parser
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_python as tspython
        _python_parser = Parser(Language(tspython.language()))
    except Exception as e:
        print(f"Warning: tree-sitter-python unavailable ({e}). Coupling will be 0.")
        _python_parser = None
    return _python_parser


def _collect_calls(node, calls):
    if node.type == 'call':
        func = node.child_by_field_name('function')
        if func is not None:
            if func.type == 'identifier':
                name = func.text.decode('utf-8')
            elif func.type == 'attribute':
                attr = func.child_by_field_name('attribute')
                name = attr.text.decode('utf-8') if attr else None
            else:
                name = None
            if name:
                calls.add(name)
    for child in node.children:
        _collect_calls(child, calls)


def count_function_calls(source_code):
    """Count unique non-trivial function calls using tree-sitter.
    Works correctly for both module-level functions and class methods."""
    parser = _get_python_parser()
    if parser is None:
        return 0
    try:
        tree = parser.parse(bytes(source_code, 'utf-8'))
    except Exception:
        return 0

    calls = set()
    _collect_calls(tree.root_node, calls)
    calls -= _PYTHON_TRIVIAL_FUNCS
    calls = {c for c in calls if not (c.startswith('__') and c.endswith('__'))}
    return len(calls)


def extract_function_source(file_path, start_line, end_line):
    """Extract source code for a specific function."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        return ''.join(lines[start_line - 1:end_line])
    except (IOError, IndexError):
        return ""


def is_test_file(path):
    """Return True if path looks like a test file that should not be labeled faulty."""
    parts = path.replace("\\", "/").split("/")
    filename = parts[-1]
    return (
        filename.startswith("test_") or
        filename.endswith("_test.py") or
        "tests" in parts or
        "test" in parts
    )


# ===========================
# 1. EXTRACT FUNCTIONS
# ===========================
def extract_functions_from_path(repo_path):
    """
    Extract all functions from Python files in a path.
    Returns: {file: {function_name: {start, end, complexity, lines, coupling}}}
    """
    functions_by_file = {}
    EXCLUDE_DIRS = {".venv", "venv", ".git", "__pycache__", ".pytest_cache"}

    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]

        for f in files:
            if not f.endswith(".py"):
                continue

            file_path = os.path.join(root, f)
            rel_path = os.path.relpath(file_path, repo_path).replace("\\", "/")

            try:
                analysis = lizard.analyze_file(file_path)
                functions_by_file[rel_path] = {}

                for func in analysis.function_list:
                    function_source = extract_function_source(file_path, func.start_line, func.end_line)
                    coupling = count_function_calls(function_source)

                    functions_by_file[rel_path][func.name] = {
                        "start": func.start_line,
                        "end": func.end_line,
                        "complexity": func.cyclomatic_complexity,
                        "lines": func.length,
                        "coupling": coupling
                    }
            except Exception:
                continue

    return functions_by_file


# ===========================
# 2. PARSE PATCH TO GET MODIFIED FUNCTIONS
# ===========================
def parse_patch_for_functions(patch_text):
    """
    Parse unified diff to extract modified files and line ranges.

    Uses the OLD (buggy) side of each hunk header so the line ranges match
    the buggy commit that we check out for function extraction.

    Returns: {file: [(start_line, end_line), ...]}
    """
    modified_ranges = {}
    current_file = None

    for line in patch_text.split("\n"):
        if line.startswith("--- a/"):
            filename = line[6:].strip()
            if filename and filename != "/dev/null":
                current_file = filename
                if current_file not in modified_ranges:
                    modified_ranges[current_file] = []

        elif line.startswith("@@") and current_file:
            match = re.search(r"-(\d+)(?:,(\d+))?", line)
            if match:
                start = int(match.group(1))
                count = int(match.group(2)) if match.group(2) else 1
                end = start + count
                modified_ranges[current_file].append((start, end))

    return modified_ranges


def get_modified_functions(functions_by_file, modified_ranges):
    """
    Find which functions were modified based on line ranges.
    Returns: set of (file, function_name)
    """
    modified_functions = set()

    for file, ranges in modified_ranges.items():
        if file not in functions_by_file:
            continue

        for func_name, func_info in functions_by_file[file].items():
            func_start = func_info["start"]
            func_end = func_info["end"]

            for mod_start, mod_end in ranges:
                if not (func_end < mod_start or func_start > mod_end):
                    modified_functions.add((file, func_name))
                    break

    return modified_functions


# ===========================
# 3. CALCULATE CHURN SCORE
# ===========================
def calculate_churn_score(repo_path, file_path, func_info, reference_commit, max_age_days=365):
    """
    Calculate churn score for a function using git blame at the reference commit.

    Formula matches hotspots.py exactly: per-line recency weight summed over all
    lines in the function.  Reference date is the buggy commit date (not "now"),
    so the training values are comparable to what hotspots.py produces when run
    on a live codebase at the moment a bug is introduced.
    """
    try:
        repo = Repo(repo_path)
        ref_commit = repo.commit(reference_commit)
        commit_date = ref_commit.committed_datetime
        if commit_date.tzinfo is None:
            commit_date = commit_date.replace(tzinfo=timezone.utc)

        start_line = int(func_info["start"])
        end_line = int(func_info["end"])

        try:
            blame_output = repo.git.blame("--line-porcelain", reference_commit, "--", file_path)
        except GitCommandError:
            repo.close()
            return 0.0

        repo.close()

        current_line = None
        current_timestamp = None
        total_churn = 0.0

        for line in blame_output.splitlines():
            match = re.match(r"^([0-9a-f]+)\s+\d+\s+(\d+)", line)
            if match:
                current_line = int(match.group(2))
                current_timestamp = None
                continue

            if line.startswith("author-time "):
                try:
                    current_timestamp = int(line.split()[-1])
                except (ValueError, IndexError):
                    continue

            if line.startswith("\t"):
                if (current_timestamp is not None and current_line is not None and
                        start_line <= current_line <= end_line):
                    commit_time = datetime.fromtimestamp(current_timestamp, tz=timezone.utc)
                    age_days = (commit_date - commit_time).days
                    if 0 <= age_days <= max_age_days:
                        total_churn += (max_age_days - age_days) / max_age_days

        return total_churn

    except Exception:
        return 0.0


# ===========================
# 4. MAIN EXTRACTION FUNCTION
# ===========================
def extract_methods_from_bug(repo_path, bugsinpy_projects_path, project_name, bug_number):
    """
    Extract faulty/non-faulty methods for a single bug.

    Faulty  = functions whose body overlaps the bug patch (old/buggy side),
              excluding test files.
    Non-faulty = random sample from the rest of the repo (also excluding test
                 files), at NON_FAULTY_RATIO × num_faulty.
    """
    bug_path = os.path.join(bugsinpy_projects_path, project_name, "bugs", str(bug_number))
    bug_info_path = os.path.join(bug_path, "bug.info")
    patch_path = os.path.join(bug_path, "bug_patch.txt")

    if not os.path.exists(bug_info_path) or not os.path.exists(patch_path):
        return []

    bug_info = {}
    try:
        with open(bug_info_path) as f:
            for line in f:
                line = line.strip()
                if "=" in line:
                    key, value = line.split("=", 1)
                    bug_info[key.strip()] = value.strip().strip('"')
    except Exception:
        return []

    buggy_commit = bug_info.get("buggy_commit_id")
    if not buggy_commit:
        return []

    try:
        with open(patch_path) as f:
            patch_text = f.read()
    except Exception:
        return []

    modified_ranges = parse_patch_for_functions(patch_text)
    if not modified_ranges:
        return []

    try:
        repo = Repo(repo_path)
        try:
            repo.git.checkout(buggy_commit, force=True)
        except GitCommandError as e:
            print(f" checkout failed: {e}")
            return []

        functions_by_file = extract_functions_from_path(repo_path)
        repo.close()
    except Exception as e:
        print(f" error: {e}")
        return []

    modified_functions = get_modified_functions(functions_by_file, modified_ranges)
    faulty_set = {
        (f, fn) for f, fn in modified_functions if not is_test_file(f)
    }

    if not faulty_set:
        return []

    rng = random.Random(hash((project_name, bug_number)) & 0xFFFFFFFF)

    non_faulty_pool = []
    for file, funcs in functions_by_file.items():
        if is_test_file(file):
            continue
        for func_name in funcs:
            if (file, func_name) not in faulty_set:
                non_faulty_pool.append((file, func_name, funcs[func_name]))

    num_to_sample = len(faulty_set) * NON_FAULTY_RATIO
    selected_non_faulty = rng.sample(non_faulty_pool, min(num_to_sample, len(non_faulty_pool)))

    methods_data = []

    for file, func_name in faulty_set:
        func_info = functions_by_file[file][func_name]
        churn = calculate_churn_score(repo_path, file, func_info, buggy_commit)
        methods_data.append({
            "project": project_name,
            "bug_id": bug_number,
            "file": file,
            "function_name": func_name,
            "churn": churn,
            "complexity": func_info["complexity"],
            "lines": func_info["lines"],
            "coupling": func_info["coupling"],
            "is_faulty": 1
        })

    for file, func_name, func_info in selected_non_faulty:
        churn = calculate_churn_score(repo_path, file, func_info, buggy_commit)
        methods_data.append({
            "project": project_name,
            "bug_id": bug_number,
            "file": file,
            "function_name": func_name,
            "churn": churn,
            "complexity": func_info["complexity"],
            "lines": func_info["lines"],
            "coupling": func_info["coupling"],
            "is_faulty": 0
        })

    return methods_data


# ===========================
# 5. MAIN PIPELINE
# ===========================
def get_repo_cache_dir():
    cache_dir = os.path.join(os.path.expanduser("~"), ".bugsinpy_repo_cache")
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def get_or_clone_repo(project_url, project_name):
    cache_dir = get_repo_cache_dir()
    repo_cache_path = os.path.join(cache_dir, project_name)

    if os.path.exists(repo_cache_path) and os.path.exists(os.path.join(repo_cache_path, ".git")):
        print(f"  Using cached repository")
        return repo_cache_path

    if os.path.exists(repo_cache_path):
        print(f"  Cache directory exists but is not a git repo — removing and re-cloning...", end="", flush=True)
        shutil.rmtree(repo_cache_path, ignore_errors=True)

    print(f"  Cloning repository...", end="", flush=True)
    try:
        result = subprocess.run(
            ["git", "clone", project_url, repo_cache_path],
            capture_output=True, text=True, timeout=180
        )
        if result.returncode != 0:
            print(f" FAILED")
            return None
        print(f" Done (cached)")
        return repo_cache_path
    except subprocess.TimeoutExpired:
        print(f" TIMEOUT")
        shutil.rmtree(repo_cache_path, ignore_errors=True)
        return None
    except Exception as e:
        print(f" ERROR: {e}")
        shutil.rmtree(repo_cache_path, ignore_errors=True)
        return None


def extract_all_methods(bugsinpy_projects_path, output_csv, only_project=None):
    all_methods = []
    project_stats = []

    projects = sorted([d for d in os.listdir(bugsinpy_projects_path)
                       if os.path.isdir(os.path.join(bugsinpy_projects_path, d))])

    for project in projects:
        if only_project is not None and project != only_project:
            continue

        project_path = os.path.join(bugsinpy_projects_path, project)
        bugs_path = os.path.join(project_path, "bugs")
        project_info_path = os.path.join(project_path, "project.info")

        if not os.path.exists(bugs_path) or not os.path.exists(project_info_path):
            continue

        project_url = None
        try:
            with open(project_info_path) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("github_url"):
                        project_url = line.split("=", 1)[1].strip().strip('"')
                        break
        except Exception:
            continue

        if not project_url:
            continue

        print(f"Processing project: {project}")
        project_start = time.time()

        repo_path = get_or_clone_repo(project_url, project)
        if not repo_path:
            continue

        bug_dirs = sorted([d for d in os.listdir(bugs_path) if os.path.isdir(os.path.join(bugs_path, d))])

        project_faulty = 0
        project_non_faulty = 0

        for bug_dir in bug_dirs:
            try:
                bug_number = int(bug_dir)
                print(f"  Bug {bug_number:3d}...", end="", flush=True)

                methods = extract_methods_from_bug(repo_path, bugsinpy_projects_path, project, bug_number)
                all_methods.extend(methods)

                faulty_count = sum(1 for m in methods if m["is_faulty"] == 1)
                non_faulty_count = sum(1 for m in methods if m["is_faulty"] == 0)
                project_faulty += faulty_count
                project_non_faulty += non_faulty_count
                print(f" {faulty_count} faulty, {non_faulty_count} non-faulty")
            except ValueError:
                continue
            except Exception as e:
                print(f" ERROR: {e}")
                continue

        elapsed = time.time() - project_start
        print(f"  -> {project_faulty} faulty, {project_non_faulty} non-faulty in {elapsed:.1f}s\n")

        project_stats.append({
            "project": project,
            "faulty": project_faulty,
            "non_faulty": project_non_faulty,
            "total": project_faulty + project_non_faulty,
            "elapsed_s": round(elapsed, 1),
        })

    if all_methods:
        df = pd.DataFrame(all_methods)
        df = df.sort_values(["project", "bug_id", "file", "function_name"])
        df.to_csv(output_csv, index=False)

        stats_csv = os.path.splitext(output_csv)[0] + "_stats.csv"
        pd.DataFrame(project_stats).to_csv(stats_csv, index=False)

        print(f"\n{'='*60}")
        print(f"Extracted {len(df)} method records")
        print(f"Faulty methods:     {(df['is_faulty'] == 1).sum()}")
        print(f"Non-faulty methods: {(df['is_faulty'] == 0).sum()}")
        print(f"Ratio (non/faulty): {(df['is_faulty'] == 0).sum() / max(1, (df['is_faulty'] == 1).sum()):.1f}:1")
        print(f"Saved to:           {output_csv}")
        print(f"Stats saved to:     {stats_csv}")
        print(f"{'='*60}")
    else:
        print("\nNo methods extracted!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract faulty/non-faulty methods from BugsInPy dataset.")
    parser.add_argument("bugsinpy_projects_path", help="Path to BugsInPy projects directory")
    parser.add_argument("output_csv", help="Output CSV file path")
    parser.add_argument("--project", metavar="NAME",
                        help="Only process this project (useful for testing)")

    args = parser.parse_args()

    if not os.path.exists(args.bugsinpy_projects_path):
        print(f"Error: Path does not exist: {args.bugsinpy_projects_path}")
        sys.exit(1)

    extract_all_methods(args.bugsinpy_projects_path, args.output_csv, only_project=args.project)