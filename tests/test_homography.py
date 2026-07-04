"""Inverse homography precision tests."""

from squaresight.geometry.frames import Point2D


def test_inverse_geometry_under_threshold(identity_transform):
    t = identity_transform
    test_points = [
        Point2D(50, 50),
        Point2D(350, 450),
        Point2D(799, 799),
        Point2D(400, 400),
    ]
    for pt in test_points:
        board = t.original_to_board(pt)
        back = t.board_to_original(board)
        assert abs(back.x - pt.x) < 0.001
        assert abs(back.y - pt.y) < 0.001


def test_square_center_e2(identity_transform):
    from squaresight.geometry.anchors import square_center_board
    from squaresight.geometry.orientation import square_name_to_indices

    col, row = square_name_to_indices("e2")
    center = square_center_board(col, row)
    assert center.x == 450
    assert center.y == 650
