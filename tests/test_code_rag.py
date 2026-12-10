import pytest

from agent.code_rag import MAX_INDEX_FILES, _chunks, _read_selected_files


def test_read_selected_files_indexes_only_requested_paths(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "agent.py").write_text(
        "def complete_task():\n    return True\n", encoding="utf-8"
    )
    (tmp_path / "src" / "unrelated.py").write_text(
        "def unrelated():\n    return False\n", encoding="utf-8"
    )

    selected = _read_selected_files(tmp_path, ["src/agent.py"])

    assert list(selected) == ["src/agent.py"]
    assert "complete_task" in selected["src/agent.py"][0]


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("../outside.py", "workspace-relative"),
        (".env", "Environment files"),
        ("uv.lock", "lockfiles"),
        ("vendor/library.py", "Generated or vendor"),
    ],
)
def test_read_selected_files_rejects_unsafe_or_low_value_paths(
    tmp_path, path, message
):
    with pytest.raises(ValueError, match=message):
        _read_selected_files(tmp_path, [path])


def test_read_selected_files_limits_index_size(tmp_path):
    paths = []
    for index in range(MAX_INDEX_FILES + 1):
        path = f"src/module_{index}.py"
        target = tmp_path / path
        target.parent.mkdir(exist_ok=True)
        target.write_text("value = 1\n", encoding="utf-8")
        paths.append(path)

    with pytest.raises(ValueError, match=f"at most {MAX_INDEX_FILES}"):
        _read_selected_files(tmp_path, paths)


def test_chunks_overlap_large_files():
    text = "a" * 3200

    chunks = _chunks(text)

    assert len(chunks) > 1
    assert chunks[0][-200:] == chunks[1][:200]
