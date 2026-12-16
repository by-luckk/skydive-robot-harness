"""Metric RUA ChArUco target and detector, for real camera calibration.

Print the vector A4 PDF at 100% on flat, rigid backing. Verify both scale
bars before use. The board frame starts at the upper-left *outer* corner of
the checkerboard, not the paper. X points right, Y down, Z into the paper.
Units are mm. Corner 0 is (25,25,0); IDs increase across rows, then down.

Use OpenCV contrib 4.10+ (4.x) and NumPy. PDF creation also needs ReportLab.
Run `python rua_board.py` to write results/board-a4.pdf.
"""

from pathlib import Path

import cv2
import numpy as np

SQUARES = (7, 9)
SQUARE_MM = 25.0
MARKER_MM = 18.0
DICTIONARY = "DICT_4X4_50"
PAGE_MM = (210.0, 297.0)
LEFT_MM = (PAGE_MM[0] - SQUARES[0] * SQUARE_MM) / 2
TOP_MM = 33.0
DEFAULT_PDF = Path("results/board-a4.pdf")


def dimensions(board_id="standard"):
    if board_id == "wide":
        return (4, 5), 45.0, 33.0
    if board_id == "standard":
        return SQUARES, SQUARE_MM, MARKER_MM
    raise ValueError("unknown calibration target")


def board(board_id="standard"):
    """Return a fresh OpenCV board. Marker IDs and corner IDs are distinct."""
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, DICTIONARY))
    squares, mm, m = dimensions(board_id)
    if board_id == "wide":
        # Distinct marker IDs prevent using the metric model of the other print.
        return aruco.CharucoBoard(
            squares, mm, m, dictionary, np.arange(35, 45, dtype=np.int32)
        )
    return aruco.CharucoBoard(squares, mm, m, dictionary)


def points(board_id="standard"):
    """All inner checkerboard corners indexed by ChArUco corner ID, in mm."""
    return np.asarray(board(board_id).getChessboardCorners(), dtype=np.float64).reshape(
        -1, 3
    )


def detect(bgr, K=None, dist=None, board_id="standard"):
    """Return sorted (ids [N], object_mm [N,3], pixels [N,2]) for visible corners.

    Input is a uint8 BGR or grayscale image. Use original pixel coordinates and
    the corresponding OpenCV pinhole K and distortion vector (4/5/8/12/14).
    For rectified images pass the rectified K and no distortion. Without K,
    OpenCV uses local homographies. Output pixels are in the input frame, not
    undistorted. A miss returns three empty arrays. The caller must assess
    corner count, spatial spread, and reprojection error before solving pose.
    """
    image = np.asarray(bgr)
    if image.dtype != np.uint8 or not image.size:
        raise ValueError("Expected a nonempty uint8 image")
    if image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim != 2:
        raise ValueError("Expected BGR or grayscale")
    params = cv2.aruco.CharucoParameters()
    if K is not None:
        K = np.ascontiguousarray(K, dtype=np.float64)
        if (
            K.shape != (3, 3)
            or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], (0, 0, 1))
        ):
            raise ValueError("Expected a finite 3x3 pinhole camera matrix")
        params.cameraMatrix = K
    if dist is not None and np.size(dist):
        dist = np.asarray(dist, dtype=np.float64).squeeze()
        if (
            K is None
            or dist.ndim != 1
            or dist.size not in (4, 5, 8, 12, 14)
            or not np.isfinite(dist).all()
        ):
            raise ValueError("Expected K and an OpenCV pinhole distortion vector")
        params.distCoeffs = np.ascontiguousarray(dist.reshape(-1, 1))
    target = board(board_id)
    det = cv2.aruco.CharucoDetector(target, params)
    uv, ids, _, _ = det.detectBoard(image)
    if (
        board_id == "wide"
        and (ids is None or len(ids) < 12)
        and max(image.shape) <= 1600
    ):
        # A larger detection grid improves marker decoding at coarse resolution.
        # Undo its pixel-centre transform before reporting original sensor pixels.
        f = 3
        zoom = cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        if K is not None:
            params.cameraMatrix = (
                np.array([[f, 0, (f - 1) / 2], [0, f, (f - 1) / 2], [0, 0, 1]]) @ K
            )
        z, i, _, _ = cv2.aruco.CharucoDetector(target, params).detectBoard(zoom)
        if i is not None and (ids is None or len(i) > len(ids)):
            uv, ids = (z + 0.5) / f - 0.5, i
    if ids is None or not len(ids):
        return np.empty(0, np.int32), np.empty((0, 3)), np.empty((0, 2))
    ids = np.asarray(ids, dtype=np.int32).reshape(-1)
    order = np.argsort(ids)
    ids = ids[order]
    obj = target.getChessboardCorners()[ids].astype(np.float64)
    return ids, obj, np.asarray(uv, dtype=np.float64).reshape(-1, 2)[order]


def write_pdf(path=DEFAULT_PDF, board_id="standard"):
    """Create a 1:1 vector target, including orthogonal 100 mm check bars."""
    from reportlab.lib.units import mm
    from reportlab.pdfgen.canvas import Canvas

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    squares, square, marker_mm = dimensions(board_id)
    nx, ny = squares
    width, height = PAGE_MM
    c = Canvas(str(path), pagesize=(width * mm, height * mm), invariant=1)
    c.setTitle(f"RUA ChArUco | {nx} x {ny} | {square:g} mm | A4")
    c.setAuthor("RUA")

    def label(x, y, content, size, bold=False, right=False):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        (c.drawRightString if right else c.drawString)(
            x * mm, (height - y) * mm, content
        )

    right = width - LEFT_MM
    label(
        LEFT_MM,
        15,
        "RUA   /   ChArUco" + ("   WIDE" if board_id == "wide" else ""),
        16,
        True,
    )
    label(right, 15, "A4    /    ACTUAL SIZE    /    100%", 10, True, True)
    label(
        LEFT_MM,
        22,
        f"{nx} x {ny} squares     /     {square:g} mm square     /     {marker_mm:g} mm marker",
        9,
    )
    label(right, 22, DICTIONARY, 9, right=True)
    label(LEFT_MM, 269, "CHECK BOTH BARS", 9, True)
    label(LEFT_MM, 275, "Each must measure 100 mm.", 9)
    label(LEFT_MM, 281, "Disable scaling. Mount flat.", 9)
    label(92.5, 281, "0", 8.5)
    label(142.5, 281, "50", 8.5)
    label(right, 281, "100 mm", 8.5, right=True)

    # Draw using a physical millimetre coordinate system with Y pointing down.
    c.translate(0, height * mm)
    c.scale(mm, -mm)
    c.setLineWidth(0.21)
    c.setLineCap(0)
    c.line(92.5, 273, right, 273)
    c.line(200, 95.5, 200, 195.5)
    for i in range(11):
        n = 2.1 if i % 5 == 0 else 0.95
        x, y = 92.5 + 10 * i, 95.5 + 10 * i
        c.line(x, 273 - n, x, 273 + n)
        c.line(200 - n, y, 200 + n, y)

    target = board(board_id)
    dictionary = target.getDictionary()
    side = dictionary.markerSize + 2
    pitch = marker_mm / side
    c.translate((width - nx * square) / 2, TOP_MM)
    ink = c.beginPath()
    white_cells = set()
    for marker, quad in zip(target.getIds().reshape(-1), target.getObjPoints()):
        x, y = quad[0, :2].astype(float)
        white_cells.add((int(x // square), int(y // square)))
        bits = cv2.aruco.generateImageMarker(dictionary, int(marker), side)
        for row, col in zip(*np.where(bits == 0)):
            ink.rect(x + col * pitch, y + row * pitch, pitch, pitch)
    for row in range(ny):
        for col in range(nx):
            if (col, row) not in white_cells:
                ink.rect(col * square, row * square, square, square)
    c.drawPath(ink, stroke=0, fill=1, fillMode=1)
    c.showPage()
    c.save()
    return path


if __name__ == "__main__":
    print(write_pdf())
    print(write_pdf(DEFAULT_PDF.with_name("board-wide-a4.pdf"), "wide"))
