from pricing import demand, optimise

def test_demand_falls_when_price_rises():
    assert round(float(demand(10500, 10000, 100, -0.8))) == 96

def test_inelastic_demand_hits_price_ceiling():
    price, _, _ = optimise(10000, 100, -0.5, 1000, 8000, 12000)
    assert price == 12000

def test_elastic_demand_finds_peak():
    price, _, _ = optimise(10000, 100, -1.5, 1000, 8000, 12000)
    assert abs(price - 8333) <= 10

def test_seat_limit_is_respected():
    _, sold, _ = optimise(10000, 100, -0.8, 50, 8000, 12000)
    assert sold <= 50
