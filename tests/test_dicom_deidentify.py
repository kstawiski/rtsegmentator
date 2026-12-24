"""No identifier leaves the computer, and everything a converter reads stays the same."""
import io

import nibabel as nib
import numpy as np
import pydicom
import pytest
from pydicom.dataelem import RawDataElement
from pydicom.dataset import Dataset
from pydicom.encaps import encapsulate
from pydicom.tag import Tag
from pydicom.uid import RLELossless

import dicom_deidentify
from dicom_deidentify import DeidentificationError, deidentify_series
from rtstruct_geometry import create_rtstruct

SECRETS = ("Zażółć", "KOWALSKI", "MRN-4711", "19610203", "20240229", "093000", "Wojewódzki", "SCANNER-99", "Dr Strange",
           "ACC-55", "PRIVATE-NOTE", "059Y", "Series for Kowalski", "OVERLAY-TEXT", "192.0.2.44")


def identified(root):
    """Give each synthetic slice identity in standard, nested, private, overlay and file meta attributes."""
    for path in sorted(root.iterdir()):
        ds = pydicom.dcmread(path)
        ds.SpecificCharacterSet = "ISO_IR 192"
        ds.PatientName, ds.PatientID, ds.PatientBirthDate = "KOWALSKI^Zażółć", "MRN-4711", "19610203"
        ds.PatientSex, ds.PatientAge, ds.PatientWeight = "M", "059Y", "81.5"
        ds.StudyDate = ds.SeriesDate = ds.ContentDate = "20240229"
        ds.StudyTime = ds.SeriesTime = "093000"
        ds.StudyID, ds.AccessionNumber = "ACC-55", "ACC-55"
        ds.StudyDescription, ds.SeriesDescription = "CT for KOWALSKI", "Series for Kowalski"
        ds.InstitutionName, ds.DeviceSerialNumber = "Szpital Wojewódzki", "SCANNER-99"
        ds.ReferringPhysicianName, ds.ImageComments = "Dr Strange", "PRIVATE-NOTE"
        ds.RescaleIntercept, ds.RescaleSlope = "-1024", "1"
        reference = Dataset()
        reference.ReferencedSOPClassUID, reference.ReferencedSOPInstanceUID = ds.SOPClassUID, ds.SOPInstanceUID
        ds.ReferencedImageSequence = [reference]
        block = ds.private_block(0x0099, "ACME", create=True)
        block.add_new(0x01, "LO", "PRIVATE-NOTE MRN-4711")
        ds.add_new(0x60000022, "LO", "OVERLAY-TEXT")
        ds.file_meta.SourceApplicationEntityTitle = "SCANNER-99"
        ds.preamble = b"192.0.2.44".ljust(128, b"\0")
        ds.save_as(path, enforce_file_format=True)
    return root


def collect(source):
    sent = {}
    return deidentify_series(source, sent.__setitem__), sent


def secrets_of(root):
    """Every identifying value of the originals in the encodings a file could hold."""
    values = set(SECRETS)
    for path in root.iterdir():
        ds = pydicom.dcmread(path)
        values |= {str(ds[name].value) for name in dicom_deidentify.REPLACED}
    return [value.encode(coding) for value in values for coding in ("utf-8", "latin-1", "iso8859_2", "utf-16-le")
            if value.isascii() or coding not in ("latin-1",)]


def test_no_original_identifier_is_in_any_byte(synthetic_ct):
    identity, sent = collect(identified(synthetic_ct))
    everything = b"\n".join(name.encode() + content for name, content in sent.items())
    for secret in secrets_of(synthetic_ct):
        assert secret not in everything, secret
    allowed = {*dicom_deidentify.KEPT, *dicom_deidentify.REPLACED, *dicom_deidentify.EMPTY}
    for content in sent.values():
        ds = pydicom.dcmread(io.BytesIO(content))
        assert {element.keyword for element in ds.iterall()} <= allowed
        assert all(ds[name].value in ("", None) for name in dicom_deidentify.EMPTY)
        assert set(element.keyword for element in ds.file_meta) <= {
            "FileMetaInformationGroupLength", "FileMetaInformationVersion", "MediaStorageSOPClassUID",
            "MediaStorageSOPInstanceUID", "TransferSyntaxUID", "ImplementationClassUID", "ImplementationVersionName"}
        assert ds.preamble == b"\0" * 128
    assert list(sent) == [f"{index:06d}.dcm" for index in range(1, 13)]


def test_geometry_pixels_and_relations_stay(synthetic_ct):
    originals = [pydicom.dcmread(path) for path in sorted(identified(synthetic_ct).iterdir())]
    identity, sent = collect(synthetic_ct)
    copies = [pydicom.dcmread(io.BytesIO(content)) for content in sent.values()]
    for original, copy in zip(originals, copies):
        assert copy.PixelData == original.PixelData
        for name in dicom_deidentify.KEPT:
            assert (name in copy) == (name in original)
            if name in original:
                assert copy[name].value == original[name].value and copy[name].VR == original[name].VR
        assert identity.replacements[original.SOPInstanceUID] == copy.SOPInstanceUID == copy.file_meta.MediaStorageSOPInstanceUID
    for name in dicom_deidentify.REPLACED[1:]:
        assert len({copy[name].value for copy in copies}) == 1
    again, _ = collect(synthetic_ct)
    assert not set(again.replacements.values()) & set(identity.replacements.values())


def test_readers_see_the_same_image(synthetic_ct, tmp_path):
    import SimpleITK as sitk
    from dicom_series import ordered_dicom_files
    folder = tmp_path / "copy"
    folder.mkdir()
    deidentify_series(identified(synthetic_ct), lambda name, content: (folder / name).write_bytes(content))

    def read(source):
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(ordered_dicom_files(source))
        return reader.Execute()
    original, copy = read(synthetic_ct), read(folder)
    assert np.array_equal(sitk.GetArrayFromImage(original), sitk.GetArrayFromImage(copy))
    assert original.GetPixelID() == copy.GetPixelID()
    assert (original.GetOrigin(), original.GetSpacing(), original.GetDirection()) == (
        copy.GetOrigin(), copy.GetSpacing(), copy.GetDirection())


def test_compressed_pixels_are_not_decoded(synthetic_ct):
    path = sorted(synthetic_ct.iterdir())[0]
    ds = pydicom.dcmread(path)
    ds.compress(RLELossless)
    ds.save_as(path)
    compressed = pydicom.dcmread(path).PixelData
    _, sent = collect(synthetic_ct)
    copy = pydicom.dcmread(io.BytesIO(sent["000001.dcm"]))
    assert copy.PixelData == compressed and copy.file_meta.TransferSyntaxUID == RLELossless
    assert copy.pixel_array.shape == (32, 32)


@pytest.mark.parametrize("change,message", [
    (lambda ds: setattr(ds, "BurnedInAnnotation", "YES"), "burned into"),
    (lambda ds: setattr(ds, "NumberOfFrames", 4), "Multi-frame"),
    (lambda ds: setattr(ds, "Modality", "PT"), "Only CT and MR"),
    (lambda ds: delattr(ds, "FrameOfReferenceUID"), "no FrameOfReferenceUID"),
    (lambda ds: setattr(ds, "SeriesInstanceUID", "1.2.3"), "2 were found"),
])
def test_unsuitable_series_are_refused_without_quoting_them(synthetic_ct, change, message):
    path = sorted(identified(synthetic_ct).iterdir())[3]
    ds = pydicom.dcmread(path)
    change(ds)
    ds.save_as(path)
    with pytest.raises(DeidentificationError, match=message) as error:
        collect(synthetic_ct)
    assert not any(secret in str(error.value) for secret in (*SECRETS, str(ds.SOPInstanceUID), path.name))


def test_unreadable_and_repeated_files_are_refused(synthetic_ct, monkeypatch):
    first = sorted(synthetic_ct.iterdir())[0]
    (synthetic_ct / "zz.dcm").write_bytes(first.read_bytes())
    with pytest.raises(DeidentificationError, match="same SOP Instance UID"):
        collect(synthetic_ct)
    (synthetic_ct / "zz.dcm").write_bytes(first.read_bytes()[:900])
    with pytest.raises(DeidentificationError, match="has no Rows"):
        collect(synthetic_ct)
    (synthetic_ct / "zz.dcm").write_bytes(first.read_bytes()[132:])  # An image without the DICOM preamble.
    with pytest.raises(DeidentificationError):
        collect(synthetic_ct)

    def broken(*args, **options):
        raise ValueError("cannot parse MRN-4711")
    monkeypatch.setattr(dicom_deidentify.pydicom, "dcmread", broken)
    with pytest.raises(DeidentificationError, match="not a readable") as error:
        collect(synthetic_ct)
    assert "MRN" not in str(error.value) and error.value.__suppress_context__


def test_other_files_are_not_sent(synthetic_ct):
    (synthetic_ct / "LICENSE").write_text("MRN-4711 is not DICOM " * 40)
    (synthetic_ct / "empty").write_bytes(b"")
    identity, sent = collect(synthetic_ct)
    assert len(sent) == len(identity.files) == 12 and not any(b"MRN-4711" in content for content in sent.values())


def test_a_result_is_restored_when_the_original_has_an_unreadable_weight(synthetic_ct, tmp_path):
    # The run on the other computer had finished before the weight of the original stopped the job.
    for path in synthetic_ct.iterdir():
        ds = pydicom.dcmread(path)
        ds[0x00101030] = RawDataElement(Tag(0x00101030), "DS", 4, b"80,5", 0, False, True)
        ds.save_as(path)
    identity, sent = collect(synthetic_ct)
    copies = tmp_path / "copies"
    copies.mkdir()
    for name, content in sent.items():
        (copies / name).write_bytes(content)
    structures = create_rtstruct(copies, nib.Nifti1Image(np.zeros((32, 32, 12)), np.diag([-1., -1., 2., 1.])))
    structures.save(str(tmp_path / "result.dcm"))
    identity.restore_rtstruct(tmp_path / "result.dcm", tmp_path / "restored.dcm")
    restored = pydicom.dcmread(tmp_path / "restored.dcm")
    assert restored.PatientID == "SYNTHETIC" and not restored.PatientWeight
