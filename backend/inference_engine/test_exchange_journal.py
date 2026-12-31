"""Durable journal and Redis cache (isolated fixtures only)."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from .exchange_journal import Journal, session_id, flush, redis_client, STREAM_TTL

class ExchangeJournalTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'history.sqlite3';self.j=Journal(self.path);self.a=session_id();self.b=session_id()

    def test_persistence_order_and_session_isolation(self):
        self.j.append(self.a,'turn',{'role':'user','text':'fixture A'})
        self.j.append(self.a,'turn',{'role':'assistant','text':'fixture B'})
        self.j.append(self.b,'turn',{'role':'user','text':'fixture C'})
        reopened=Journal(self.path)
        self.assertEqual([x['text'] for x in reopened.turns(self.a)],['fixture A','fixture B'])
        self.assertEqual(reopened.turns(self.b),[{'role':'user','text':'fixture C'}]);self.assertEqual(reopened.latest(),self.b)
        self.assertEqual(len(reopened.conversations()),2);self.assertEqual([e['seq'] for e in reopened.recent()],[1,2,3])
        self.assertTrue(self.path.read_bytes().startswith(b'SQLite format 3\x00'))
        self.assertFalse(any(self.path.parent.glob('*.tmp')))
        if os.name!='nt':self.assertEqual(self.path.stat().st_mode & 0o777,0o600)

    def test_atomic_save_failure_preserves_previous(self):
        self.j.append(self.a,'turn',{'text':'keep'})
        before=self.path.read_bytes()
        with patch('inference_engine.exchange_journal.save_private_atomic',side_effect=OSError('fixture')):
            with self.assertRaises(OSError):self.j.append(self.a,'turn',{'text':'not saved'})
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(Journal(self.path).turns(self.a),[{'text':'keep'}])

    def test_pending_and_cache_fallback(self):
        self.j.append(self.a,'exchange',{'question':'fixture'},project=True)
        class Offline:
            def eval(self,*args):raise OSError('fixture offline')
            def xrevrange(self,*args,**kwargs):raise OSError('fixture offline')
        with self.assertRaises(OSError):flush(self.j,Offline())
        self.assertEqual(len(Journal(self.path).pending()[1]),1)
        events,source=self.j.recent_cached(Offline());self.assertEqual(source,'sqlite');self.assertEqual(events,self.j.recent(5))
        with self.assertRaises(ValueError):redis_client('redis://example.com:6379')
        with self.assertRaises(ValueError):redis_client('redis://127.0.0.1:6379?socket_timeout=500')

    @unittest.skipUnless(os.environ.get('NEURAFLUX_TEST_REDIS_URL'),'isolated Redis service not configured')
    def test_actual_redis_replay_cache_and_ttl(self):
        c=redis_client(os.environ['NEURAFLUX_TEST_REDIS_URL']);self.addCleanup(c.close)
        self.j.append(self.a,'turn',{'text':'fixture one'},project=True)
        self.j.append(self.a,'turn',{'text':'fixture two'},project=True)
        namespace,_=self.j.pending();key='neuraflux:exchanges:'+namespace;self.addCleanup(c.delete,key)
        with patch.object(self.j,'mark_sent',side_effect=OSError('lost acknowledgement')):
            with self.assertRaises(OSError):flush(self.j,c)
        self.assertEqual(c.xlen(key),1)
        self.assertEqual(flush(Journal(self.path),c),2)
        self.assertEqual(c.xlen(key),2);self.assertEqual(flush(self.j,c),0)
        events,source=self.j.recent_cached(c);self.assertEqual(source,'redis');self.assertEqual(events,self.j.recent(5))
        self.assertTrue(0<c.ttl(key)<=STREAM_TTL)
        c.delete(key);self.assertEqual(self.j.recent_cached(c),(self.j.recent(5),'sqlite'))

    def test_delete_is_scoped_and_sequence_never_reused(self):
        self.j.append(self.a,'turn',{'text':'first'});self.j.append(self.b,'turn',{'text':'second'})
        self.assertEqual(self.j.delete_conversation(self.a),1)
        self.assertEqual(self.j.turns(self.a),[]);self.assertEqual(self.j.turns(self.b),[{'text':'second'}])
        self.assertEqual(self.j.append(self.b,'turn',{'text':'third'}),3)
        with self.assertRaises(ValueError):self.j.append(self.a,'turn',{'text':'must not resurrect'})

    def test_api_kind_filter(self):
        self.j.append(self.a,"turn",{"text":"desktop fixture"});self.j.append(self.b,"exchange",{"text":"api fixture"})
        self.assertEqual([e["payload"]["text"] for e in self.j.recent(5,kind="exchange")],["api fixture"])

    def test_projects_chat_titles_persistence_and_filters(self):
        p=self.j.create_project("Research")
        q=self.j.create_project("Writing")
        self.j.append(self.a,"turn",{"role":"user","text":"First question"},chat_project=p)
        self.j.append(self.a,"turn",{"role":"assistant","text":"First answer"},chat_project=q)
        self.j.append(self.b,"turn",{"role":"user","text":"General question"})
        self.j.append(session_id(),"exchange",{"prompt":"API only"})
        j=Journal(self.path)
        self.assertEqual(len(j.list_chats()),2)
        self.assertEqual(j.list_chats(p,all_chats=False)[0][:3],(self.a,"First question",p))
        self.assertEqual(j.list_chats(None,all_chats=False)[0][0],self.b)
        self.assertEqual(j.list_chats(q,all_chats=False),[])
        j.rename_chat(self.a,"Renamed")
        j.move_chat(self.a,q)
        self.assertEqual(j.list_chats(q,all_chats=False)[0][:3],(self.a,"Renamed",q))
        with self.assertRaises(ValueError):j.move_chat(self.a,session_id())
        j.delete_conversation(self.a)
        self.assertEqual(Journal(self.path).list_chats(q,all_chats=False),[])
        self.assertEqual(j.turns(self.b)[0]["text"],"General question")

    def test_validation_and_size_reject(self):
        for ident,kind,payload in [('bad','turn',{}),(self.a,'bogus',{}),(self.a,'turn',{'text':'a'*140000})]:
            with self.assertRaises(ValueError):self.j.append(ident,kind,payload)
        self.assertFalse(self.path.exists())

if __name__=='__main__':unittest.main()
