"""
DEPRECATED

Needs work in order to be useful.

building_objects.py
This procedure is used for decomposing big objects into smaller building blocks.
----------
    # for a square
    >>> process_contour(cnt)
    [
        [0,0],
        [0,1],
        [1,0],
        [1,1]
    ]

TODO: move to a new file.
"""


def find_building_blocks(img, color):
    """Get bounding boxes for building blocks that compose original object.

    Returns:
        list: bounding boxes for building blocks.
    -----
    NOTE: internal functions can be moved to another file (image_processing.py).
    """

    def verify_bb(bb, other):
        """Verify that bb is not contained nor overlap by more than 1 with other bb
        """
        discard = False
        discard |= overlap(bb, other)
        corner1 = (other[0], other[1])
        corner2 = (other[0] + other[2] - 1, other[1] + other[3] - 1)
        discard |= contains(bb, corner1) and contains(bb, corner2)
        return discard

    def get_external_contours(img):
        img2gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        contours, _ = cv2.findContours(
            img2gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        return contours

    def gen_candidate_building_blocks(contour_for_grid):
        """Get candidate building blocks bounding boxes.
        """
        MIN_AREA = 4
        MIN_FILL = 80
        # create custom grid
        x = contour_for_grid[:, 0]
        y = contour_for_grid[:, 1]
        xx, yy = np.meshgrid(x, y, indexing="xy")

        rectangles = set()
        possible_rectangles = set()  # debug

        for c in range(len(set(x)) * 4):
            for r in range(len(set(y)) * 4):
                # TODO: REWRITE
                try:
                    elem = np.dstack([xx, yy])[r : r + 2, c : c + 2, :]
                    assert elem.shape == (2, 2, 2)
                    rect = elem.reshape(4, 2)
                    bb = cv2.boundingRect(rect)
                    area = bb[2] * bb[3]
                    assert area > MIN_AREA
                    possible_rectangles.add(bb)
                    roi = get_roi(img, bb)
                    fill_perc = fill_percentage(roi, color)
                    assert fill_perc > MIN_FILL
                    info = (bb, fill_perc, area)
                    rectangles.add(info)
                except Exception as e:
                    pass

        candidates = list(rectangles)
        candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
        return candidates

    def reduce_candidates(candidates):
        # Reduce building blocks
        output = []
        for index, candidate in enumerate(candidates):
            # add first element
            if index == 0:
                output.append(candidate[0])
                continue
            # verify that new element
            for bb in output:
                out = verify_bb(bb, candidate[0])
                if out:
                    break
            if out:
                continue
            else:
                output.append(candidate[0])
        return output

    external_contour = get_external_contours(img)
    contour_for_grid = process_contour(external_contour[0])
    candidates = gen_candidate_building_blocks(contour_for_grid)
    building_blocks = reduce_candidates(candidates)
    return building_blocks


def process_contour(cnt):
    """Align, reduce and expand points for custom grid.

    Args:
        cnt (ndarray): 2D array that contains points that outline contour of a shape
            in an image.

    Returns:
        ndarray:  2D array that contains points that will be used to build a custom grid.

    """
    aligned_cnt = align_contour(cnt)
    reduced_cnt = reduce_contour(aligned_cnt)
    contour_for_grid = complement_contour(reduced_cnt)
    return contour_for_grid


def reduce_contour(cnt):
    """Collapse points that are very close in 2D plane.
    """
    ret = []
    num_points = cnt.shape[0]
    taken = np.full((num_points), False, dtype=bool)
    for i in range(num_points):
        if not taken[i]:
            count = 1
            point = [cnt[i][0][0], cnt[i][0][1]]
            taken[i] = True
            for j in range(i + 1, num_points):
                dist = np.linalg.norm(cnt[i][0] - cnt[j][0])
                if dist < 5:
                    point[0] += cnt[j][0][0]
                    point[1] += cnt[j][0][1]
                    count += 1
                    taken[j] = True
            point[0] /= count
            point[1] /= count
            ret.append((point[0], point[1]))
    return np.array(ret)


def align_contour(cnt):
    """Along each axis join the points that are close.
    """
    num_points = cnt.shape[0]
    for k in range(2):
        taken = np.full((num_points), False, dtype=bool)
        for i in range(num_points):
            replace = set()
            if not taken[i]:
                count = 1
                point = cnt[i][0][k]
                taken[i] = True
                for j in range(i + 1, num_points):
                    dist = abs(cnt[i][0][k] - cnt[j][0][k])
                    if dist < 4:
                        point += cnt[j][0][k]
                        count += 1
                        taken[j] = True
                        replace.add(j)
                        replace.add(i)
                point /= count
                for idx in replace:
                    cnt[idx][0][k] = point
    return cnt


def complement_contour(cnt):
    """Add complementary points.
    """
    x = set(cnt[:, 0])
    y = set(cnt[:, 1])
    min_x = min(x)
    min_y = min(y)
    comp_points = set()
    for x, y in cnt:
        comp_points.add((x, min_y))
        comp_points.add((min_x, y))
    return np.vstack((cnt, list(comp_points)))


def fill_percentage(img, color):
    """Returns color-fill percentage for image.

    Args:
        img (ndarray): 3D array that represents an image.
        color (tuple): RGB code.

    Returns:
        float: 100-base percentage.
    """
    tmp = cv2.inRange(img, np.array(color), np.array(color))
    pixel_count = cv2.countNonZero(tmp)
    return (pixel_count * 1.0 / (img.shape[0] * img.shape[1])) * 100.0


def get_roi(img, bb):
    """Crop bounding box from image.

    Args:
        img (ndarray): 3D array that represents an image.
        bb ([type]): [description]

    Returns:
        [type]: [description]
    """
    return img[int(bb[1]) : int(bb[1] + bb[3]), int(bb[0]) : int(bb[0] + bb[2])]


def contains(bb, point):
    """Verify if point is contained in bounding box.

    Args:
        bb (tuple): bounding box.
        point (ndarray): point coordinates.

    Returns:
        bool: True, if bb contains point. False otherwise.
    """
    contained = (
        bb[0] + bb[2] >= point[0]
        and point[0] >= bb[0]
        and bb[1] + bb[3] >= point[1]
        and point[1] >= bb[1]
    )
    return contained


def overlap(bb, other):
    """Verify if bb overlaps with another bounding box.

    Args:
        bb (tuple): bounding box.
        other (tuple): bounding box.

    Returns:
        bool: True, if bounding boxes overlap. False otherwise.
    """
    overlap = (
        bb[0] + bb[2] - 1 > other[0]
        and other[0] + other[2] - 1 > bb[0]
        and bb[1] + bb[3] - 1 > other[1]
        and other[1] + other[3] - 1 > bb[1]
    )
    return overlap
