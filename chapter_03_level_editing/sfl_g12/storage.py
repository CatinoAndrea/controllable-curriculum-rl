"""Fsync checkpoints and exactly-once operation journal; ambiguous calls STOP."""
import hashlib
import os
from pathlib import Path
import pickle
import sqlite3
import time


def atomic(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    with temp.open('wb') as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


class Journal:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS ops (id TEXT PRIMARY KEY, signature TEXT, status TEXT, result BLOB, seconds REAL)')
        self.db.commit()
        pending=self.db.execute("SELECT id FROM ops WHERE status='STARTED'").fetchall()
        if pending:
            self.db.close()
            raise RuntimeError('Ambiguous operation: '+str(pending)+'; STOP, no automatic retry')

    def call(self,name,descriptor,fn,guard=lambda:None):
        signature=hashlib.sha256(pickle.dumps(descriptor,protocol=4)).hexdigest()
        prior=self.db.execute('SELECT signature,status,result FROM ops WHERE id=?',(name,)).fetchone()
        if prior:
            if prior[0]!=signature or prior[1]!='DONE': raise RuntimeError('Journal signature/status conflict: '+name)
            return pickle.loads(prior[2])
        guard()
        self.db.execute('INSERT INTO ops VALUES (?,?,?,NULL,NULL)',(name,signature,'STARTED'));self.db.commit()
        t=time.monotonic(); result=fn()
        # fn must synchronously transfer all accelerator results to host before returning.
        payload=pickle.dumps(result,protocol=4)
        self.db.execute('UPDATE ops SET status=?, result=?, seconds=? WHERE id=?',('DONE',payload,time.monotonic()-t,name));self.db.commit()
        return result

    def rows(self):
        return [(name,seconds,pickle.loads(result)) for name,seconds,result in self.db.execute("SELECT id,seconds,result FROM ops WHERE status='DONE' ORDER BY rowid")]
