import unittest
from unittest.mock import patch
from evaluation.development import MODELS
from models.gliner2 import Settings
SAUDI, SHA = MODELS["Saudi"]["checkpoint"], MODELS["Saudi"]["revision"]
from models.base import NERInput, PreviousValue
from models.gliner2 import GLiNER2Model, schema_fields
from models.text_offsets import preprocess, source_span


class SaudiTests(unittest.TestCase):
    def setUp(self):
        self.x = NERInput("Meet وَخـالِدٌ at ١٢", ["people"], {"people":"list<person>"}, {})

    def test_cleanup_and_original_offsets(self):
        text, intervals = preprocess(self.x.message,"card_digits")
        self.assertEqual(text,"Meet وخالد at 12")
        for word,raw in [("وخالد","وَخـالِدٌ"),("12","١٢")]:
            i = text.index(word)
            a,b = source_span(intervals,i,i+len(word))
            self.assertEqual(self.x.message[a:b],raw)
        self.assertEqual(preprocess("س\u200fـارة ۱۲","card")[0],"سارة ۱۲")
        self.assertEqual(preprocess("فِي ۱۲","digits")[0],"فِي 12")
        text, offsets = preprocess("ا\u0654حمد","card")
        self.assertEqual(text,"أحمد")
        self.assertEqual(source_span(offsets,0,1),(0,2))

    def test_language(self):
        def keys(lang):
            return list(schema_fields(self.x,Settings(language=lang)))
        self.assertEqual(keys("english"),["person"])
        self.assertEqual(keys("arabic"),["شخص"])
        self.assertEqual(keys("script"),["شخص"])
        self.assertEqual(keys("ar_first"),["شخص / person"])
        self.assertEqual(keys("separate"),["person","شخص"])
        self.x.to_extract.append("cc")
        self.x.input_types["cc"]="list<person>"
        self.assertEqual(len(keys("separate")),4)
        self.assertEqual(len(keys("ar_first")),2)

    @patch("gliner2.AutoExtractor.from_pretrained")
    def test_adapter_and_history(self,loader):
        adapter = GLiNER2Model(SAUDI,revision=SHA,language="separate",context_strategy="prepend",
                               preprocessing="card_digits")
        loader.assert_called_once_with(SAUDI,revision=SHA,local_files_only=True)
        adapter.model.config.max_len=4096
        self.x.previously_extracted["people"]=PreviousValue(["وخالد"],"turn")

        def extract(text, labels, **kwargs):
            def mention(i):
                return dict(text="وخالد",start=i,end=i+5,confidence=.9)
            old,new = mention(text.index("وخالد")),mention(text.rindex("وخالد"))
            return {"entities":{"person":[old,new],"شخص":[new]}}
        adapter.model.extract_entities.side_effect=extract
        self.assertEqual(adapter.predict(self.x),{"people":["وَخـالِدٌ"]})
        self.assertEqual(len(adapter.trace["rejected"]),1)
        self.assertEqual(adapter.trace["duplicates"],1)
