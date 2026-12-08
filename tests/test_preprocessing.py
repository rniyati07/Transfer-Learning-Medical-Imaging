import cv2
import numpy as np
import pytest
from src.preprocessing import HairSettings, decode_rgb, resize_rgb, hair_mask, remove_hair, preprocess_rgb


def fixture():
    a=np.full((60,80,3),(170,140,110),dtype=np.uint8)
    cv2.line(a,(5,5),(75,55),(10,10,10),2)
    return a


def test_rgb_decode(tmp_path):
    a=np.full((20,30,3),(255,10,30),dtype=np.uint8)
    p=tmp_path/'color.png'; p.write_bytes(cv2.imencode('.png',cv2.cvtColor(a,cv2.COLOR_RGB2BGR))[1].tobytes())
    np.testing.assert_array_equal(decode_rgb(p),a)


def test_bad_decode(tmp_path):
    p=tmp_path/'broken.jpg'; p.write_bytes(b'not an image')
    with pytest.raises(ValueError): decode_rgb(p)


def test_resize_and_standard():
    a=fixture(); y=preprocess_rgb(a); assert y.shape==(224,224,3) and y.dtype==np.uint8
    np.testing.assert_array_equal(y,resize_rgb(a))
    assert resize_rgb(a,(20,30)).shape==(20,30,3)


def test_hair_mask():
    a=fixture(); mask=hair_mask(a); assert mask.shape==a.shape[:2] and mask.dtype==np.uint8
    assert set(np.unique(mask))=={0,255} and mask[30,40]==255


def test_inpaint_preservation_and_repeat():
    a=fixture(); before=a.copy(); out,mask=remove_hair(a,return_mask=True)
    np.testing.assert_array_equal(a,before); np.testing.assert_array_equal(out[mask==0],a[mask==0])
    assert np.any(out[mask>0]!=a[mask>0]); np.testing.assert_array_equal(out,remove_hair(a))
    assert out.dtype==np.uint8 and out.shape==a.shape


def test_empty_mask():
    a=np.full((32,40,3),150,dtype=np.uint8); out,mask=remove_hair(a,return_mask=True)
    assert not mask.any(); np.testing.assert_array_equal(a,out)


def test_pipeline_and_invalid_settings():
    a=fixture(); s=HairSettings(); y=preprocess_rgb(a,'hair_removal',s)
    np.testing.assert_array_equal(y,resize_rgb(remove_hair(a,s)))
    with pytest.raises(ValueError): preprocess_rgb(a,'hair_removal')
    with pytest.raises(ValueError): preprocess_rgb(a,'invalid')
    with pytest.raises(ValueError): HairSettings(kernel_size=4)
    with pytest.raises(ValueError): HairSettings(threshold=0)
    with pytest.raises(ValueError): resize_rgb(a.astype(float))



def test_directional_filter_preserves_lines_rejects_small_blobs():
    from src.preprocessing import retain_linear_mask
    mask = np.zeros((100, 120), dtype=np.uint8)
    cv2.line(mask, (10,20), (100,20), 255, 1)
    cv2.line(mask, (10,35), (45,70), 255, 1)
    cv2.circle(mask, (90,75), 2, 255, -1)
    out = retain_linear_mask(mask, 11)
    assert out[20,50] == 255 and out[50,25] == 255
    assert not out[70:81,85:96].any()
    assert np.all(out <= mask)
    np.testing.assert_array_equal(out, retain_linear_mask(mask, 11))


def test_directional_hair_settings():
    a = fixture()
    b = HairSettings(kernel_size=9, threshold=25)
    c = HairSettings(kernel_size=9, threshold=25, line_filter_length=11)
    assert np.all(hair_mask(a,c) <= hair_mask(a,b))
    out,mask = remove_hair(a,c,return_mask=True)
    np.testing.assert_array_equal(out[mask==0],a[mask==0])
    with pytest.raises(ValueError): HairSettings(line_filter_length=10)
