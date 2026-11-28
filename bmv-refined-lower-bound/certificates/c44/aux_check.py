# confirm the closed forms of the reduced denominators and the ratio bounds used near the corner (S,V)=(0,1)
from polys44 import F, S, V, ctx, one
Z = one - V; W = V * S; Y = Z + W
p23r = Z**2 * 3 / 5 + Z * W + W**2 * 3 / 7
p32r = Z**2 * 3 / 5 + Z * W / 5 + W**2 / 35
e23r = Z**2 * 4 / 5 + Z * W * 4 / 5 + W**2 / 7
print("p23r closed form:", F["p23r"] == p23r, " p32r:", F["p32r"] == p32r, " e23r:", F["e23r"] == e23r)
print("7 p23r - 3Y^2 =", 7 * p23r - 3 * Y**2, "   (= 6/5 Z^2 + Z W)")
print("35 p32r - Y^2 =", 35 * p32r - Y**2, "   (= 20 Z^2 + 5 Z W)")
print("7 e23r - Y^2 =", 7 * e23r - Y**2, "   (= 23/5 Z^2 + 18/5 Z W)")
