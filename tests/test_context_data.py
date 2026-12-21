import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from landscape.context_data import generate


class ContextDataTest(unittest.TestCase):
    def test_scored_token_matches_its_earlier_dependency(self):
        for kind in ("D3","D4"):
            split=generate(kind,{"train":16,"validation":6,"test":6},32,51300)
            seen=set()
            for rows,tags in split.values():
                self.assertTrue(seen.isdisjoint(map(tuple,rows)))
                seen.update(map(tuple,rows))
                b,i=np.nonzero(tags[:,:,0])
                earlier=i-tags[b,i,0]
                self.assertTrue(np.all(earlier>=0))
                np.testing.assert_array_equal(rows[b,i],rows[b,earlier]+(4 if kind=="D3" else 0))

    def test_copy_held_out_values_have_disjoint_pair_offsets(self):
        data=generate("D4",{"train":16,"validation":8,"test":8},32,51300)
        for key,(rows,_) in data.items():
            gaps=set()
            for row in rows:
                for i in np.flatnonzero(row==16):
                    if i+4<len(row):
                        values={int(row[j]):int(row[j+1]) for j in (i+1,i+3)}
                        gaps.add((values[21]-values[20])%8)
            self.assertEqual(gaps,{"train":{0,1,2,3,5,6},"validation":{4},"test":{7}}[key])


if __name__=="__main__":
    unittest.main()
