import unittest
from desktop_capture import pixel_box


class DisplayCoordinatesTests(unittest.TestCase):
    def test_retina_coordinates_scale_once(self):
        scene={'x':100,'y':80,'width':500,'height':300}
        self.assertEqual(pixel_box(scene,(1440,900),(2880,1800)),(200,160,1200,760))

    def test_normal_display_has_no_extra_scale(self):
        scene={'x':100,'y':80,'width':500,'height':300}
        self.assertEqual(pixel_box(scene,(1440,900),(1440,900)),(100,80,600,380))

    def test_out_of_bounds_region_is_rejected(self):
        for scene in [{'x':-1,'y':0,'width':300,'height':300},
                      {'x':1300,'y':0,'width':300,'height':300},
                      {'x':0,'y':0,'width':float('nan'),'height':300}]:
            with self.assertRaises(ValueError):
                pixel_box(scene,(1440,900),(2880,1800))
