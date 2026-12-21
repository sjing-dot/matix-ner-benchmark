import unittest
from unittest.mock import patch

from gliner.data_processing.tokenizer import WordsSplitter

from models.base import NERInput
from models.gliner import GLiNERModel, MODEL_ID, REVISION
from evaluation.development import MODELS
X, SHA = MODELS["X"]["checkpoint"], MODELS["X"]["revision"]


class XLTests(unittest.TestCase):
    @patch("models.gliner.GLiNER.from_pretrained")
    def test_hybrid_role_labels_and_repeated_arabic_spans(self, loader):
        request = NERInput("نور، نور ١٢", ["people", "cc"],
                           {"people": "list<person>", "cc": "list<person>"}, {})
        self.assertEqual(list(WordsSplitter("whitespace")(request.message)),
                         [("نور", 0, 3), ("،", 3, 4), ("نور", 5, 8), ("١٢", 9, 11)])
        model = GLiNERModel(X, revision=SHA, label_strategy="hybrid",
                            threshold=.55, flat_ner=True, multi_label=False)

        def predict(text, labels, **options):
            self.assertEqual(text, request.message)
            self.assertEqual(len(set(labels)), 2)
            self.assertEqual(options, dict(threshold=.55, flat_ner=True, multi_label=False))
            return [dict(start=a, end=b, label=labels[i]) for a, b, i in
                    [(5, 8, 0), (0, 3, 0), (0, 3, 0), (0, 3, 1)]]

        loader.return_value.predict_entities.side_effect = predict
        self.assertEqual(model.predict(request), {"people": ["نور", "نور"], "cc": ["نور"]})

    def test_explicit_splitter_is_local_and_isolated(self):
        with (patch("models.gliner.GLiNER.from_pretrained") as loader,
              patch("gliner.model.UniEncoderSpanGLiNER") as cls,
              patch("huggingface_hub.hf_hub_download") as download,
              patch("transformers.AutoTokenizer.from_pretrained") as tokenizer):
            splitter = WordsSplitter()
            GLiNERModel(X,revision=SHA,words_splitter=splitter)
            download.assert_called_once_with(X,"gliner_config.json",revision=SHA,local_files_only=True)
            tokenizer.assert_called_once_with(X,revision=SHA,local_files_only=True)
            self.assertIs(cls.data_processor_class.call_args.args[2],splitter)
            self.assertIs(loader.call_args.kwargs["data_processor"],cls.data_processor_class.return_value)
            GLiNERModel()
            loader.assert_called_with(MODEL_ID,revision=REVISION,map_location="cpu",local_files_only=True)
