from portia.pull import _group_files, _pick_gguf_group, _slug, guess_tool_format


def test_pick_prefers_q5_k_m():
    files = [
        "model-Q4_0.gguf",
        "model-Q5_K_M.gguf",
        "model-Q8_0.gguf",
        "readme.md",
    ]
    stem, picked = _pick_gguf_group(_group_files(files), None)
    assert picked == ["model-Q5_K_M.gguf"]


def test_pick_respects_pattern():
    files = ["a-q4_0.gguf", "a-q8_0.gguf"]
    stem, picked = _pick_gguf_group(_group_files(files), "*q8_0*")
    assert picked == ["a-q8_0.gguf"]


def test_pick_falls_back_to_first():
    files = ["weird-imx.gguf", "weird-xyz.gguf"]
    stem, picked = _pick_gguf_group(_group_files(files), None)
    assert picked == ["weird-imx.gguf"]


def test_sharded_files_grouped():
    files = [
        "Kimi-K2.6-Q4_K_M-00001-of-00003.gguf",
        "Kimi-K2.6-Q4_K_M-00002-of-00003.gguf",
        "Kimi-K2.6-Q4_K_M-00003-of-00003.gguf",
        "Kimi-K2.6-Q8_0-00001-of-00005.gguf",
        "mmproj-F16.gguf",
    ]
    groups = _group_files(files)
    assert set(groups) == {"Kimi-K2.6-Q4_K_M", "Kimi-K2.6-Q8_0", "mmproj-F16"}
    assert len(groups["Kimi-K2.6-Q4_K_M"]) == 3
    assert len(groups["Kimi-K2.6-Q8_0"]) == 1


def test_mmproj_skipped_by_default():
    files = ["mmproj-F16.gguf", "model-Q4_K_M.gguf"]
    stem, picked = _pick_gguf_group(_group_files(files), None)
    assert stem == "model-Q4_K_M"


def test_mmproj_selectable_with_pattern():
    files = ["mmproj-F16.gguf", "model-Q4_K_M.gguf"]
    stem, picked = _pick_gguf_group(_group_files(files), "mmproj*")
    assert stem == "mmproj-F16"


def test_sharded_pick_returns_all_parts():
    files = [
        "m-Q4_K_M-00001-of-00003.gguf",
        "m-Q4_K_M-00002-of-00003.gguf",
        "m-Q4_K_M-00003-of-00003.gguf",
    ]
    stem, picked = _pick_gguf_group(_group_files(files), None)
    assert stem == "m-Q4_K_M"
    assert len(picked) == 3
    assert picked[0].endswith("00001-of-00003.gguf")


def test_slug():
    assert _slug("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q5_k_m.gguf") \
        == "qwen2.5-0.5b-instruct-q5_k_m"


def test_heuristic_qwen():
    h = guess_tool_format("Qwen/Qwen2.5-Coder-14B-Instruct-GGUF")
    assert h is not None
    assert h.format == "qwen"
    assert h.chat_template is None


def test_heuristic_hermes():
    h = guess_tool_format("NousResearch/Hermes-3-Llama-3.1-8B-GGUF")
    assert h is not None
    # Hermes wins over llama3.1 because it's listed first.
    assert h.format == "hermes"


def test_heuristic_none():
    assert guess_tool_format("Mistral-7B-Instruct-v0.3-GGUF") is None


def test_embedding_repo_detection():
    from portia.pull import is_embedding_repo

    assert is_embedding_repo("nomic-ai/nomic-embed-text-v1.5-GGUF")
    assert is_embedding_repo("CompendiumLabs/bge-large-en-v1.5-gguf")
    assert not is_embedding_repo("Qwen/Qwen2.5-0.5B-Instruct-GGUF")
