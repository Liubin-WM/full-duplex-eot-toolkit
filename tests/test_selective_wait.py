import unittest

import numpy as np

from full_duplex_eot.selective_wait import NS, Segment, Session, _intervals, options, prepare, replay


def segment(c, sid, times, probs, stop):
    return Segment(c,sid,int(stop*NS),np.rint(np.asarray(times)*NS).astype(np.int64),
                   np.asarray(probs),np.arange(len(times))*0.1,np.arange(len(times)))


class WaitEngineTests(unittest.TestCase):
    def test_intervals_for_all_short_binary_inputs(self):
        from itertools import product
        seg = segment(0,1,[.1,.2,.3,.4,.5],[0.]*5,.6)
        for mask in product((False,True),repeat=5):
            starts, ends = _intervals(seg, np.asarray(mask))
            actual = [any(a<=t<b for a,b in zip(starts,ends)) for t in seg.times]
            self.assertEqual(actual,list(mask))

    def test_k_confirmation_and_local_features(self):
        seg = segment(0,1,[.1,.2,.3,.4,.5,.6],[.4,.6,.8,.6,.9,.9],.7)
        op = options(Session('fixture',[seg],NS),.7)
        np.testing.assert_allclose(op.X,[[.8,.2,.2,.2]])
        for mode, want in [('immediate',.3),('k2',.6),('k3',None),('defer',.5)]:
            out = replay(op,mode)
            self.assertEqual([x['time_s'] for x in out],[] if want is None else [want])

    def test_defer_only_first_then_uses_original_threshold(self):
        seg=segment(0,1,[.1,.2,.3,.4],[.7,.4,.7,.9],.5)
        op=options(Session('fixture',[seg],NS),.6,.8)
        self.assertEqual(replay(op,'selective',[True])[0]['time_s'],.4)
        self.assertEqual(replay(op,'selective',[False])[0]['time_s'],.1)
        seg=segment(0,1,[.1,.2,.3],[.7,.65,.4],.4)
        op=options(Session('fixture',[seg],NS),.6,.8)
        self.assertEqual(replay(op,'selective',[True])[0]['time_s'],.2)

    def test_pending_at_expiry_and_cancellation(self):
        one=segment(0,1,[.1],[.9],.2)
        other=segment(1,1,[.2],[.9],.3)
        for ticks, probs, stop, expect in [
            ([1.,2.2],[.9,.9],2.4,2.1),  # commit between two actual heads
            ([1.,2.1,2.3],[.9,.1,.8],2.4,2.3), # exactly at expiry a low head wins
            ([1.,1.4],[.9,.1],2.2,None),
            ([1.],[.9],2.1,None), # exact expiry coincides with restart
            ([1.],[.9],2.100000001,2.1)]:
            two=segment(0,2,ticks,probs,stop)
            op=options(Session('fixture',[one,two,other],3*NS),.7)
            actions=replay(op,'immediate')
            self.assertEqual([a['time_s'] for a in actions if a['channel']==0],
                             [.1] + ([] if expect is None else [expect]))
            self.assertEqual([a['time_s'] for a in actions if a['channel']==1],[.2])

    def test_vad_and_eof_clock(self):
        m=lambda t,e:{'channel':0,'available_at':t,'event':e}
        cache={'rows':[], 'vad_messages':[m(.1,'start'),m(.2,'end'),m(.5,'start'),m(.7,'end')],
               'duration_ns':NS}
        requests=[]
        for t,ready,sid,end in [(.30,.31,1,.19),(.4,.5,1,.19),(.75,.8,2,.69),(.9,1.0,2,.69),(.99,1.01,2,.69)]:
            requests.append(dict(channel=0,segment_id=sid,request_at=t,complete_at=ready,score=.8))
            cache['rows'].append(dict(channel=0,segment_id=sid,source_time=t,segment_end=end))
        data=prepare(cache,requests)
        self.assertEqual([seg.indices.tolist() for seg in data.segments],[[0],[2,3]])
        delayed=prepare(cache,requests,policy_service_ns=100_000_000)
        self.assertEqual([seg.indices.tolist() for seg in delayed.segments],[[0],[2]])

    def test_empty_and_no_next(self):
        one=segment(0,1,[.2],[.9],.21)
        s=Session('fixture',[one],NS)
        empty=options(s,.95)
        self.assertEqual(empty.X.shape,(0,4))
        self.assertEqual(replay(empty,'selective',[]),[])
        self.assertEqual(replay(options(s,.8),'defer'),[])

if __name__ == '__main__':
    unittest.main()
