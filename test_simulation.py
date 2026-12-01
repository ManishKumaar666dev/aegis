from aegis.simulation import run_accuracy_simulation


def test_ideal_sensors_are_exact_and_consumer_gnss_meets_10m_target():
    assert run_accuracy_simulation("ideal", -90.0, trials=3).object_mean_m < 0.01
    assert run_accuracy_simulation("consumer_gnss", -90.0, trials=10).object_mean_m <= 10.0
