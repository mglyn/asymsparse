"""CPU checks for quota and workspace contracts shared by all model adapters."""
import unittest
from asymsparse.backends.sm90.routing.centroid import allocation
from asymsparse.backends.sm90.compensation.k1_tail import workspace_plan

class OperatorContractTests(unittest.TestCase):
    def test_ragged_budget_and_full_keep(self):
        for n,prefix in [(37737,512),(75600,512),(93840,0),(1040,0)]:
            for keep in [.15,1.]:
                counts,quotas,pairs=allocation(n,keep,prefix)
                self.assertEqual(len(quotas),(n-prefix+127)//128)
                self.assertTrue((quotas>=0).all() and (quotas<=n-prefix).all())
                self.assertLessEqual(pairs,int(keep*n*n))
                if keep==1.:self.assertEqual(pairs,n*n)
        with self.assertRaises(ValueError):allocation(1040,.1,512)

    def test_workspace_bound(self):
        for n,h,prefix in [(37737,56,512),(75600,40,512),(93840,32,0)]:
            for mb in [16,1024]:
                batch,qchunk,size=workspace_plan(n,h,head_batch=2,workspace_mb=mb,prefix=prefix)
                self.assertGreater(batch,0);self.assertLessEqual(batch,2)
                self.assertGreater(qchunk,0);self.assertLessEqual(size,mb*1024**2)

if __name__=='__main__':unittest.main()
