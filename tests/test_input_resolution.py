"""Working-resolution geometry, timing, no upscaling and fixed video references."""
from pathlib import Path
import tempfile,json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from frame_reader import OrderedFrameReader
from seat_detection import SeatDetector
from target_selection import TrackObservation
import integrated_app as app


class Capture:
    def __init__(self,frames):
        self.frames=frames
        self.index=0
    def read(self):
        if self.index==len(self.frames):return False,None
        result=self.frames[self.index];self.index+=1
        return True,result
    def get(self,prop):
        assert prop==cv2.CAP_PROP_POS_MSEC
        return (self.index-1)*1000/30


def read_frame(shape,max_size=(1920,1080)):
    source=np.zeros(shape,dtype=np.uint8)
    with OrderedFrameReader(Capture([source]),prefetch=False,max_size=max_size) as reader:
        success,result,timestamp=reader.read()
        assert success and timestamp==0
        return source,result,reader.geometry


class InputResolutionTests(unittest.TestCase):
    def test_4k_is_halved_with_explicit_coordinate_mapping(self):
        source,frame,geometry=read_frame((2160,3840,3))
        self.assertEqual(frame.shape,(1080,1920,3))
        self.assertEqual(source.shape,(2160,3840,3))
        self.assertEqual(geometry['source_size'],(3840,2160))
        self.assertEqual(geometry['processing_size'],(1920,1080))
        self.assertEqual(geometry['source_to_processing_scale'],(.5,.5))
        self.assertEqual(geometry['coordinate_system'],'processing_frame_pixels')

    def test_original_mode_keeps_native_buffer(self):
        source,frame,geometry=read_frame((2160,3840,3),None)
        self.assertIs(frame,source)
        self.assertEqual(geometry['source_to_processing_scale'],(1.,1.))
        self.assertEqual(geometry['resize_interpolation'],'none')

    def test_already_1080p_passes_through_without_copy(self):
        source,frame,geometry=read_frame((1080,1920,3))
        self.assertIs(frame,source)
        self.assertEqual(geometry['resize_interpolation'],'none')

    def test_smaller_videos_are_never_upscaled(self):
        source,frame,geometry=read_frame((720,1280,3))
        self.assertIs(frame,source)
        self.assertEqual(geometry['processing_size'],(1280,720))

    def test_four_by_three_keeps_aspect_without_padding_or_crop(self):
        _,frame,geometry=read_frame((1200,1600,3))
        self.assertEqual(frame.shape,(1080,1440,3))
        self.assertEqual(geometry['source_to_processing_scale'],(.9,.9))

    def test_portrait_fits_bounds_with_rounding_only(self):
        _,frame,geometry=read_frame((1920,1080,3))
        self.assertEqual(frame.shape,(1080,608,3))
        self.assertLessEqual(abs(frame.shape[1]/frame.shape[0]-1080/1920),1/frame.shape[0])
        self.assertEqual(geometry['processing_size'],(608,1080))

    def test_odd_dimensions_record_both_actual_axis_scales(self):
        _,frame,geometry=read_frame((1125,2001,3))
        sx,sy=geometry['source_to_processing_scale']
        self.assertEqual(frame.shape,(1079,1920,3))
        self.assertAlmostEqual(2001*sx,1920)
        self.assertAlmostEqual(1125*sy,1079)
        self.assertAlmostEqual((100*sx)/sx,100)
        self.assertAlmostEqual((300*sy)/sy,300)

    def test_area_shrink_keeps_average_instead_of_nearest_sample(self):
        source=np.repeat(np.array([[0,40],[80,120]],dtype=np.uint8)[:,:,None],3,axis=2)
        with OrderedFrameReader(Capture([source]),prefetch=False,max_size=(1,1)) as reader:
            _,frame,_=reader.read()
        np.testing.assert_array_equal(frame,np.full((1,1,3),60,dtype=np.uint8))
        self.assertEqual(int(source[1,1,0]),120)

    def test_resize_preserves_every_source_timestamp_in_both_execution_modes(self):
        for prefetch in (True,False):
            capture=Capture([np.full((6,10,3),i,dtype=np.uint8) for i in range(5)])
            with self.subTest(prefetch=prefetch),OrderedFrameReader(capture,prefetch=prefetch,max_size=(5,3)) as reader:
                rows=[]
                while True:
                    success,frame,timestamp=reader.read()
                    if not success:break
                    rows.append((int(frame[0,0,0]),timestamp,frame.shape))
                self.assertEqual(rows,[(i,i*1000/30,(3,5,3)) for i in range(5)])

    def test_source_dimension_change_is_rejected_before_using_fixed_baselines(self):
        capture=Capture([np.zeros((4,8,3),np.uint8),np.zeros((8,16,3),np.uint8)])
        with OrderedFrameReader(capture,max_size=(8,4)) as reader:
            self.assertTrue(reader.read()[0])
            with self.assertRaisesRegex(ValueError,'dimensions changed'):
                reader.read()

    def test_bad_bounds_are_rejected_before_work_is_scheduled(self):
        for size in ((0,1080),(-1,1),(True,2),(2.0,2),(2,),[1,2,3],'1080p'):
            with self.subTest(size=size),self.assertRaises(ValueError):
                OrderedFrameReader(Capture([]),max_size=size)

    def test_geometry_is_unavailable_until_read_and_external_edit_cannot_change_it(self):
        with OrderedFrameReader(Capture([np.zeros((6,10,3),np.uint8)]),prefetch=False,max_size=(5,3)) as reader:
            self.assertIsNone(reader.geometry)
            reader.read()
            snapshot=reader.geometry
            snapshot['source_size']=(1,1)
            self.assertEqual(reader.geometry['source_size'],(10,6))

    def test_config_and_cli_can_restore_original_resolution(self):
        self.assertEqual(app.build_parser().parse_args([]).input_resolution,'1080p')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'settings.json'
            path.write_text(json.dumps({'input_resolution':'1080p'}))
            self.assertEqual(app.parse_args(['--settings',str(path),'--input-resolution','original']).input_resolution,'original')
            path.write_text(json.dumps({'input_resolution':'720p'}))
            with patch('sys.stderr'),self.assertRaises(SystemExit):app.parse_args(['--settings',str(path)])

    def test_seat_coverage_and_iou_are_invariant_when_all_boxes_share_scale(self):
        roi=np.array([100.,100.,300.,500.])
        person=np.array([150.,120.,450.,600.])
        native=SeatDetector(roi=roi).update(None,TrackObservation(1,person,True,10,0,0),0,frame_shape=(2160,3840,3))
        reduced=SeatDetector(roi=roi*.5).update(None,TrackObservation(1,person*.5,True,10,0,0),0,frame_shape=(1080,1920,3))
        self.assertEqual(native.state,reduced.state)
        self.assertAlmostEqual(native.coverage,reduced.coverage)
        self.assertAlmostEqual(native.iou,reduced.iou)

    def test_manual_roi_conversion_uses_processing_pixels(self):
        shape=(1080,1920,3)
        expected=np.array([[400.,200.],[800.,600.]])
        mapped=app.display.to_display(expected,shape)
        rect=(mapped[0,0],mapped[0,1],mapped[1,0]-mapped[0,0],mapped[1,1]-mapped[0,1])
        actual=app.display_roi_to_source(rect,shape)
        np.testing.assert_allclose(actual,[400,200,800,600],atol=1)


if __name__=='__main__':unittest.main()
