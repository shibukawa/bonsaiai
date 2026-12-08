"""One object of x through a fused decoder layer's core (iron_dense_layer.py's DenseStep,
iron_lfm3_layer.py's Lfm3Step): the worker program's part both have the same, in their kernels'
protocol of counts (cnt, the phase's plan):

  begin on the object; for each of cnt[1] out-blocks: block on each of its cnt[2] weight blocks,
  cnt[11] exchanges with the peer core (peer_tx, then peer_rx), emit cnt[3] halves of y; the
  object released; then xblock on each of cnt[4] more objects of x, and tail emitting cnt[5]
  halves of y.

i32 casts a loop index for the kernels (index.casts(T.i32(), v)). Only these two read it
(amdtools.LMHash).
"""


def run_object(x_f, w_f, y_f, tx_f, rx_f, st, cnt, i32, begin, block, emit, xblock, tail, peer_tx, peer_rx):
    from aie.iron.controlflow import range_

    x = x_f.acquire(1)
    begin(x, st, cnt)
    for o in range_(cnt[1]):
        for b in range_(cnt[2]):
            blk = w_f.acquire(1)
            block(blk, x, st, cnt, i32(o), i32(b))
            w_f.release(1)
        for _ in range_(cnt[11]):
            ptx = tx_f.acquire(1)
            peer_tx(st, cnt, i32(o), ptx)
            tx_f.release(1)
            prx = rx_f.acquire(1)
            peer_rx(st, cnt, i32(o), prx)
            rx_f.release(1)
        for q in range_(cnt[3]):
            y = y_f.acquire(1)
            emit(st, x, cnt, i32(o), i32(q), y)
            y_f.release(1)
    x_f.release(1)
    for b in range_(cnt[4]):
        xb = x_f.acquire(1)
        xblock(xb, st, cnt, i32(b))
        x_f.release(1)
    for q in range_(cnt[5]):
        y = y_f.acquire(1)
        tail(st, cnt, i32(q), y)
        y_f.release(1)
