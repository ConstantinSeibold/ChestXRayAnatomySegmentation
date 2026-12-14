"""A header window that clips nearly the whole radiograph is ignored; an ordinary one is applied."""
import unittest
import warnings

import numpy as np
from pydicom.dataset import Dataset

from cxas.file_io import VOI_CLIPPED_SHARE, dicom_to_unit_array


def radiograph(center=None, width=None, photometric="MONOCHROME2"):
    ds = Dataset()
    ds.Rows, ds.Columns = 64, 64
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 14, 13, 0
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.SOPInstanceUID = "1.2.3"
    if center is not None:
        ds.WindowCenter, ds.WindowWidth = center, width
    a = np.tile(np.linspace(500, 4000, 64), (64, 1)).astype(np.uint16)
    a[:, :8] = 0                     # a black border, as radiographs have
    return ds, a


class TestDicomWindow(unittest.TestCase):
    def test_a_ct_lung_window_on_a_radiograph_is_ignored(self):
        ds, a = radiograph(-600, 1600)          # the header of the LIDC digitised films
        info = {}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            out = dicom_to_unit_array(ds, a.astype(np.float64), info=info)
        self.assertTrue(info["voi_ignored"])
        self.assertGreaterEqual(info["voi_clipped_share"], VOI_CLIPPED_SHARE)
        self.assertTrue(any("clips" in str(x.message) for x in w))
        self.assertAlmostEqual(float(out.min()), 0.0)
        self.assertAlmostEqual(float(out.max()), 1.0)
        self.assertGreater(len(np.unique(out)), 50)          # a gradient, not a white image

    def test_an_ordinary_window_is_applied(self):
        ds, a = radiograph(2000, 3000)
        info = {}
        out = dicom_to_unit_array(ds, a.astype(np.float64), info=info)
        self.assertFalse(info["voi_ignored"])
        self.assertLess(info["voi_clipped_share"], VOI_CLIPPED_SHARE)
        self.assertGreater(len(np.unique(out)), 30)

    def test_no_window_is_min_max(self):
        ds, a = radiograph()
        info = {}
        out = dicom_to_unit_array(ds, a.astype(np.float64), info=info)
        self.assertFalse(info["voi_ignored"])
        self.assertIsNone(info["voi_clipped_share"])
        np.testing.assert_allclose(out, (a - a.min()) / np.ptp(a), atol=1e-6)

    def test_monochrome1_still_inverted_when_the_window_is_ignored(self):
        ds, a = radiograph(-600, 1600, photometric="MONOCHROME1")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = dicom_to_unit_array(ds, a.astype(np.float64))
        self.assertAlmostEqual(float(out[0, 0]), 1.0)        # the black border becomes white


if __name__ == "__main__":
    unittest.main()
