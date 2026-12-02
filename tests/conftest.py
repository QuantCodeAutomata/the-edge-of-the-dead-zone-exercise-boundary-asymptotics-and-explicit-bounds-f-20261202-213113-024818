"""Shared pytest configuration.

This repository's experiments use only model parameters from the paper (a
strike, a volatility, a rate, dividend dates/amounts); there is no market-data
dependent experiment, so no market_data marker or data fixture is required.
Register the marker anyway for forward compatibility with the testing
conventions used across this family of replications.
"""
import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "market_data: test depends on a live market-data API call"
    )
    config.addinivalue_line(
        "markers", "slow: test runs a full numerical solver and takes longer"
    )
