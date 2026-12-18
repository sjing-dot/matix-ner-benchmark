import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from gliner.data_processing.tokenizer import StanzaWordsSplitter, WordsSplitter
from stanza.resources.common import DEFAULT_MODEL_DIR

from experiments.runner import Trial, current, save
from experiments.gliner_x_profile import OUT as OLD
from experiments.runner import Config
from experiments.tables import read
from models.base import NERInput
from models.gliner import GLiNERModel


def frozen():
    choices = {k:Config(**v) for k,v in read(OLD/"frozen.json").items()}
    assert list(choices.values())==[Config("simple",.5,"A"),Config("hybrid",.55,"A"),
                                    Config("hybrid",.55,"A","ar_first")]
    return choices


def make_splitter(kind):
    if kind=="builtin":
        return WordsSplitter("whitespace")
    if kind!="stanza":
        raise ValueError(kind)
    splitter=StanzaWordsSplitter(download_on_missing=False)
    assert splitter._pipelines["en"] is not None
    return splitter


def widths(words,text,value):
    if value not in text:
        return "nonliteral"
    candidates=[j-i+1 for i,(_,a,_) in enumerate(words) if a is not None and text.startswith(value,a)
                for j,(_,_,b) in enumerate(words) if j>=i and b==a+len(value)]
    return min(candidates) if candidates else "unaligned"


def token_info(words,text,spans):
    invalid=mismatch=0
    for w,a,b in words:
        if a is None or b is None or not 0<=a<b<=len(text):
            invalid+=1
        elif text[a:b]!=w:
            mismatch+=1
    return dict(words=words,invalid=invalid,mismatch=mismatch,widths=[widths(words,text,v) for v in spans])


class Observed:
    """Keep native splitter outputs for verification without touching the tokens."""
    def __init__(self,splitter):
        self.splitter=splitter
        self.calls=[]

    def __call__(self,text):
        words=list(self.splitter(text))
        self.calls.append((text,words))
        return iter(words)


class SplitterTests(unittest.TestCase):
    def test_builtin_default_and_options(self):
        text="نور، Sara ١٢"
        self.assertEqual(list(make_splitter("builtin")(text)),list(WordsSplitter()(text)))
        with self.assertRaises(ValueError):
            make_splitter("auto")

    def test_missing_expanded_word_offsets_are_observed(self):
        info=token_info([("ل",None,None),("البيت",None,None)],"للبيت",["للبيت"])
        self.assertEqual(info["invalid"],2)
        self.assertEqual(info["widths"],["unaligned"])
        with self.assertRaises(TypeError):
            current([dict(start=None,end=2)],0,5)

    def test_original_order_duplicates_and_overlaps(self):
        x=NERInput("نور، نور",["a","b"],{"a":"list<person>","b":"person"},{})
        native=[dict(start=a,end=b,label=k) for a,b,k in
                [(5,8,"a"),(0,3,"b"),(0,3,"a"),(0,3,"a")]]
        self.assertEqual(GLiNERModel.format_spans(x,{"a":"a","b":"b"},native),
                         {"a":["نور","نور"],"b":"نور"})

    def test_frozen_trial_isolation(self):
        adapter=Mock()
        choices=frozen()
        a,b=[Trial(adapter,choices[k]) for k in ("best","low")]
        a.trace.append({})
        self.assertEqual(b.trace,[])
        self.assertNotEqual(a.config.language,b.config.language)

    def test_trace_persistence(self):
        a=Observed(make_splitter("builtin"))
        text="Meet نور at 5:30."
        self.assertEqual(list(a(text)),list(WordsSplitter()(text)))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"trace.json"
            save(path,a.calls)
            self.assertEqual(read(path)[0][1][1],["نور",5,8])
            with self.assertRaises(FileExistsError):
                save(path,[])


@unittest.skipUnless(all((Path(DEFAULT_MODEL_DIR)/lang/"tokenize").is_dir() for lang in ("ar","en")),
                     "Requires offline Stanza en and ar resources")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splitter=make_splitter("stanza")

    def test_runtime(self):
        s=self.splitter
        self.assertIsInstance(s,StanzaWordsSplitter)
        self.assertFalse(s.download_on_missing)
        for lang in ("ar","en"):
            p=s._ensure_pipeline(lang)
            self.assertIn("tokenize",p.processors)
            self.assertIs(s._ensure_pipeline(lang),p)

    def test_empty(self):
        self.assertEqual(list(self.splitter("")),[])

    def test_arabic_mixed_and_digits(self):
        for text in ("سأذهب وبالرياض غدا.","Meet نور at ٣ PM."):
            words=list(self.splitter(text))
            for w,a,b in words:
                self.assertEqual(w,text[a:b])
            if "الرياض" in text:
                self.assertEqual(widths(words,text,"الرياض"),1)
            else:
                self.assertIn(("٣",12,13),words)

    def test_english_multiword_offsets(self):
        text="Can't meet at 5PM. Email test@example.com"
        words=list(self.splitter(text))
        self.assertEqual(words[:2],[("Ca",0,2),("n't",2,5)])
        self.assertEqual(widths(words,text,"test@example.com"),1)
        self.assertEqual(widths(words,text,"Can't"),2)

    def test_url_punctuation(self):
        text="Please read https://example.com/Hi before tomorrow."
        words=list(self.splitter(text))
        self.assertEqual(widths(words,text,"https://example.com/Hi"),1)
        self.assertTrue(all(text[a:b]==w for w,a,b in words))
