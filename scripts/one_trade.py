starting_money = 100000

asset_a_return = 0.02
asset_b_return = 0.01

pair_return = asset_a_return - asset_b_return

strategy_return = 0.5 * pair_return

profit = starting_money * strategy_return

final_money = starting_money + profit

print("Starting money: ₹", starting_money)
print("Asset A return:", asset_a_return * 100, "%")
print("Asset B return:", asset_b_return * 100, "%")
print("Pair return:", pair_return * 100, "%")
print("Strategy return:", strategy_return * 100, "%")
print("Profit: ₹", profit)
print("Final money: ₹", final_money)