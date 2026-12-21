import unittest
from models import uie_m as u


class UIEMTests(unittest.TestCase):
    def test_native_pairing(self):
        text="John أحمد"
        row=dict(first=1,offsets=[[0,0],[0,4],[5,9],[0,0]],
                 start=[0,.8,.4,0],end=[0,.5,.9,0])
        self.assertEqual(u.decode(row,text,.5)[0]["text"],text)
        self.assertEqual([v["text"] for v in u.decode(row,text,.3)],["John","أحمد"])
        row["end"][1]=0
        hit=u.decode(row,text,.3)[0]
        self.assertEqual(hit["start"],5)
        self.assertAlmostEqual(hit["probability"],.36)
        self.assertEqual(u.decode(row,text,.9),[])
        row["offsets"][2][1]=20
        self.assertRaises(ValueError,u.decode,row,text)

    def test_structures_and_overlap(self):
        inp=u.NERInput("A B",["x","y"],dict(x="list<person>",y="person"),{})
        hits={"person":[dict(text="A",probability=.6),dict(text="B",probability=.9)]}
        labels=dict.fromkeys(inp.to_extract,"person")
        self.assertEqual(u.convert(inp,labels,hits),dict(x=["A","B"],y=["A","B"]))
        self.assertEqual(u.convert(inp,labels,hits,"schema"),dict(x=["A","B"],y="B"))
        self.assertEqual(u.convert(inp,labels,{"person":[]}),{})

    @unittest.skipUnless((u.ENV/"bin/python").exists() and (u.WEIGHTS/"model_state.pdparams").exists(),
                         "requires the local Paddle installation and verified checkpoint")
    def test_live_worker(self):
        model=u.UIEMModel(fold_padding=True)
        try:
            self.assertEqual(model.info["device"],"cpu")
            inp=u.NERInput("Schedule a meeting with أحمد tomorrow in الرياض.",
                           ["person","city"],{"person":"person","city":"city"},{})
            first=model.predict(inp)
            self.assertEqual(first,model.predict(inp))
            self.assertEqual(first,dict(person="أحمد",city="الرياض"))
            self.assertRaises(RuntimeError,model.predict,u.NERInput("hello "*600,["city"],{"city":"city"},{}))
            self.assertEqual(model.predict(u.NERInput("Hi",[],{},{})),{})
        finally:
            model.close()
