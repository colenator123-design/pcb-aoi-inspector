from scripts.evaluate import intersection_over_union, match_boxes


def test_intersection_over_union():
    assert intersection_over_union((0, 0, 10, 10), (5, 5, 15, 15)) == 25 / 175


def test_greedy_matching_counts_unmatched_boxes():
    predictions = [(0, 0, 10, 10), (50, 50, 60, 60)]
    targets = [(1, 1, 11, 11), (80, 80, 90, 90)]

    assert match_boxes(predictions, targets, threshold=0.25) == (1, 1, 1)
