"""The saved AIS tokenizer must restore its codec and learned BPE merges."""
import json

from mango.mol_tokenizers.factory import TokenizerFactory


def test_ais_v2_bpe_save_load(tmp_path):
    tokenizer = TokenizerFactory.create(
        representation="atom_in_smiles",
        tokenization="bpe",
        representation_kwargs={"codec_version": "mango_v2"},
        vocab_size=32,
        min_frequency=1,
        verbose=False,
    )
    molecules = ["CCO", "CCN", "CCC"]
    encoded = [tokenizer.representation.convert_from_smiles(s) for s in molecules]
    tokenizer.train(encoded)
    tokenizer.save_pretrained(tmp_path)
    metadata = tmp_path / "config.json"
    config = json.loads(metadata.read_text())
    assert config["representation_config"]["codec"] == "mango_ais"
    # Existing paper tokenizers use the earlier name for the same codec.
    config["representation_config"]["codec"] = "litr_ais"
    metadata.write_text(json.dumps(config))
    restored = TokenizerFactory.from_pretrained(tmp_path)

    for smiles, native in zip(molecules, encoded, strict=True):
        assert restored.representation.convert_from_smiles(smiles) == native
        tokens = restored.encode(native)
        assert tokens == tokenizer.encode(native)
        assert restored.unk_token_id not in tokens
        assert restored.representation.convert_to_smiles(restored.decode(tokens)) == smiles


def test_custom_special_tokens_save_load(tmp_path):
    tokenizer = TokenizerFactory.create(
        representation="smiles",
        tokenization="atomwise",
        pad_token="<PAD>",
        unk_token="<UNK>",
        bos_token="<BOS>",
        eos_token="<EOS>",
    )
    tokenizer.train(["CCO", "CCN", "c1ccccc1"])
    tokenizer.save_pretrained(tmp_path)
    restored = TokenizerFactory.from_pretrained(tmp_path)

    assert restored.pad_token == "<PAD>"
    assert restored.bos_token == "<BOS>"
    assert restored.eos_token == "<EOS>"
    assert restored.unk_token == "<UNK>"
    assert restored.pad_token_id == tokenizer.pad_token_id
    assert restored.encode("CCO") == tokenizer.encode("CCO")
