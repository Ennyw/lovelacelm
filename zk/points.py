"""snarkjs JSON points -> compressed BLS12-381 bytes (the format Plutus expects)"""
p=0x1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab
def g1(P):
    x,y=int(P[0]),int(P[1]); assert (y*y-x**3-4)%p==0
    return (x|(1<<383)|((1<<381) if y>(p-1)//2 else 0)).to_bytes(48,"big").hex()
def g2(P):
    (x0,x1),(y0,y1)=[[int(v) for v in c] for c in P[:2]]
    big=(y1>(p-1)//2) if y1 else (y0>(p-1)//2)
    return (x1|(1<<383)|((1<<381) if big else 0)).to_bytes(48,"big").hex()+x0.to_bytes(48,"big").hex()
