"""LRU of fixed-address recurrence buffers. Never owns a KV allocation."""
from collections import OrderedDict

COUNTS = {1:4, 4:3, 8:2, 16:1}

class RowPool:
    def __init__(self, slots):
        self.slots = {b: OrderedDict(enumerate(items)) for b, items in slots.items()}
        self.owners = {}
        self.hits = self.misses = self.flushes = 0

    def bucket(self, n):
        return next((b for b in sorted(self.slots) if 0 < n <= b), None)

    def evict(self, b, index):
        ids, rows = self.owners.pop((b,index), ((), ()))
        slot = self.slots[b][index]
        for i, row in enumerate(rows):
            slot.store(i, row)
        slot.clear()
        self.flushes += bool(ids)

    def flush(self, ids=None):
        ids = None if ids is None else set(ids)
        for (b,index), (group,_) in list(self.owners.items()):
            if ids is None or ids.intersection(group):
                self.evict(b,index)

    def acquire(self, ids, rows):
        ids,rows=tuple(ids),tuple(rows)
        if not ids or len(ids)!=len(set(ids)) or len(ids)!=len(rows):
            raise ValueError('invalid cache rows')
        b=self.bucket(len(ids))
        pool=self.slots[b]
        for (bb,index),(group,old) in self.owners.items():
            if bb==b and group==ids and all(a is c for a,c in zip(old,rows)):
                pool.move_to_end(index); self.hits+=1
                return b,pool[index],True
        self.flush(ids)
        index=next((i for i in pool if (b,i) not in self.owners), next(iter(pool)))
        if (b,index) in self.owners: self.evict(b,index)
        slot=pool[index]
        for i,row in enumerate(rows): slot.load(i,row)
        self.owners[b,index]=ids,rows
        pool.move_to_end(index); self.misses+=1
        return b,slot,False
