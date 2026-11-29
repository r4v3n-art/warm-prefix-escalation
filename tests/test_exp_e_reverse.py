from unittest import TestCase, mock
from experiments.paper3.exp_e_reverse import native, abort_at, calibrate, hash_ids


class ReverseTests(TestCase):
    def test_pre_sampler_margins_trigger_without_reading_rest(self):
        consumed=[]
        def stream(*args):
            for j in range(65):
                consumed.append(j)
                yield dict(content="a",tokens=[7],completion_probabilities=[
                    dict(top_logprobs=[dict(logprob=-.1),dict(logprob=-.6)])])
            raise AssertionError("Must close the stream on abort")
        with mock.patch("experiments.paper3.exp_e_reverse.events",stream):
            r=native("none",[1,2],tau=.51)
        self.assertEqual(r["abort_token_pos"],32)
        self.assertEqual(len(consumed),32)

    def test_fold_calibration_excludes_held_out_label(self):
        tasks=[dict(name=str(i),tau=1,ids_sha256="x",tests_passed=0,abort_token_pos=32) for i in range(10)]
        rows=[dict(task=str(i),small=dict(ids_sha256=hash_ids([i]),margins=[.5+i]*64),
                   verdict=dict(passed=0 if i%2 else 6,total=6)) for i in range(10)]
        folds=[dict(fold=i,held_out_tasks=[str(2*i),str(2*i+1)],
                    train_tasks=[str(j) for j in range(10) if j//2!=i]) for i in range(5)]
        a,g=calibrate(tasks,rows,folds)
        rows[0]["verdict"]["passed"]=0
        b,h=calibrate(tasks,rows,folds)
        self.assertEqual(g["mode"],"refit_backend_oof")
        self.assertEqual(a["0"],b["0"])
        self.assertEqual(g["folds"]["0"],h["folds"]["0"])
        self.assertEqual(abort_at([.5]*31,.51),None)
