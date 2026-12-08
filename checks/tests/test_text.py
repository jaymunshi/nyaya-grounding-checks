from nyaya_checks import unlocked_names, untraced_numbers

SRC = "CoreWeave (CRWV) reported revenue of $1,213.6 million, up 12.5% from a year earlier."


def test_traced_number_passes():
    assert untraced_numbers(SRC, "Revenue was $1,213.6 million.") == []


def test_invented_number_fails():
    assert untraced_numbers(SRC, "Revenue grew 14.2%.") == ["14.2"]


def test_invented_name_fails():
    assert unlocked_names(SRC, "Crown Venture Partners reported revenue.") == ["Crown Venture Partners"]
