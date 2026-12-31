
from datetime import datetime, timedelta
from xml.etree.ElementTree import Element, ElementTree, SubElement

import numpy as np
import pytest

from hong2p import thor


def _date_xml(date: datetime, utime: float) -> Element:
    xml = Element('ThorImageExperiment')
    SubElement(xml, 'Date', date=date.strftime('%m/%d/%Y %H:%M:%S'), uTime=str(utime))
    return xml


def test_get_thorimage_time():
    utime = 1583776800.5
    local_time = datetime.fromtimestamp(utime)

    # 'date' is local time of acquisition computer, which may be in a different
    # timezone than the computer running the tests
    for tz_offset in (timedelta(0), timedelta(hours=3), timedelta(hours=-5, minutes=-30)):
        xml = _date_xml(local_time + tz_offset, utime)
        assert thor.get_thorimage_time(xml) == local_time

    # not a timezone offset (including in negative direction, which used to pass)
    for bad_offset in (timedelta(minutes=10), timedelta(seconds=-5), timedelta(hours=30)):
        with pytest.raises(AssertionError):
            thor.get_thorimage_time(_date_xml(local_time + bad_offset, utime))


def _layout_xml(*, fast_z: bool = True, average_num: int = 1, enable_b: bool = False,
    unnamed_zstage_first: bool = False) -> Element:

    xml = Element('ThorImageExperiment')
    SubElement(xml, 'Name', name='test')
    SubElement(xml, 'LSM', pixelX='8', pixelY='6', frameRate='30',
        averageMode='0' if average_num == 1 else '1', averageNum=str(average_num)
    )
    if unnamed_zstage_first:
        SubElement(xml, 'ZStage', steps='1', stepSizeUM='0')

    SubElement(xml, 'ZStage', name='ThorZPiezo', steps='3', stepSizeUM='10')
    SubElement(xml, 'Streaming', enable='1', zFastEnable='1' if fast_z else '0',
        flybackFrames='1'
    )
    # B enabled w/ zero gain still has data in the .raw file, so it should be counted
    SubElement(xml, 'PMT', enableA='1', gainA='50', enableB='1' if enable_b else '0',
        gainB='0'
    )
    return xml


def test_get_thorimage_dims():
    assert thor.get_thorimage_dims(_layout_xml()) == ((8, 6), 3, 1)
    assert thor.get_thorimage_dims(_layout_xml(enable_b=True)) == ((8, 6), 3, 2)

    # the named ZStage, wherever it is
    assert thor.get_thorimage_z_xml(_layout_xml(unnamed_zstage_first=True)) == 3
    assert thor.get_thorimage_zstep_um(_layout_xml(unnamed_zstage_first=True)) == 10

    # Steps are not used when streaming without fast Z, but are for anatomical stacks.
    xml = _layout_xml(fast_z=False)
    assert thor.get_thorimage_dims(xml) == ((8, 6), 1, 1)
    xml.find('Streaming').set('enable', '0')
    assert thor.get_thorimage_dims(xml) == ((8, 6), 3, 1)


def test_get_thorimage_n_flyback_xml():
    assert thor.get_thorimage_n_flyback_xml(_layout_xml()) == 1
    assert thor.get_thorimage_n_flyback_xml(_layout_xml(fast_z=False)) == 0


def test_get_thorimage_fps_xml():
    assert thor.get_thorimage_fps_xml(_layout_xml()) == 30
    assert thor.get_thorimage_fps_xml(_layout_xml(fast_z=False, average_num=2)) == 15

    # ThorImage does not actually average frames with fast Z, even if configured to
    with pytest.warns(UserWarning, match='frame averaging'):
        assert thor.get_thorimage_fps_xml(_layout_xml(average_num=2)) == 30

    assert thor.get_thorimage_fps_xml(_layout_xml(average_num=2),
        before_averaging=True
    ) == 30


def test_read_movie(tmp_path):
    """Single plane movies have no Z dimension, even if XML has leftover ZStage steps."""
    # 2 volumes, of 3 planes and 1 flyback frame each, with fast Z
    n_frames = 8
    for fast_z in (True, False):
        for n_channels in (1, 2):
            xml = _layout_xml(fast_z=fast_z, enable_b=(n_channels == 2))
            xml.find('Streaming').set('frames', str(n_frames))

            thorimage_dir = tmp_path / '2020-01-01' / '1' / f'{fast_z}_{n_channels}'
            thorimage_dir.mkdir(parents=True)
            ElementTree(xml).write(thorimage_dir / 'Experiment.xml')

            data = np.arange(n_frames * n_channels * 6 * 8, dtype='<u2').reshape(
                (n_frames, n_channels, 6, 8)
            )
            data.tofile(thorimage_dir / 'Image_0001_0001.raw')

            expected = data[:, 0]
            if fast_z:
                expected = expected.reshape((2, 4, 6, 8))[:, :3]

            movie = thor.read_movie(thorimage_dir, discard_channel_b=True)
            assert np.array_equal(movie, expected)


def _notes_xml(notes: str) -> Element:
    xml = Element('ThorImageExperiment')
    SubElement(xml, 'Date', date='11/19/2022 21:50:16', uTime='1668923416')
    SubElement(xml, 'ExperimentNotes', text=notes)
    return xml


def test_parse_thorimage_notes():
    """Tests blank lines, text on the same line as the YAML path, and more.
    """
    expected = {'odors': '10/5 (old)', 'foil': '"AL bigger"',
        'prose': 'first line\nlast'
    }

    for notes in (
            'first line\r\nfoil: "AL bigger"\r\n1_stimuli/1_stimuli_0.yaml\r\n'
            'odors: 10/5 (old)\r\nlast',
            # blank lines, and a missing newline after YAML path
            'first line\r\nfoil: "AL bigger"\r\n\r\n  \r\n'
            '1_stimuli.yaml odors: 10/5 (old)\r\nlast\r\n'
        ):
        assert thor.parse_thorimage_notes(_notes_xml(notes)) == expected

    # no YAML path, no space after key, and ':' not after first word
    assert thor.parse_thorimage_notes(_notes_xml(
        'odors:6/7\r\nextra diag odors: 11/30'
    )) == {'odors': '6/7', 'prose': 'extra diag odors: 11/30'}

    # there should still not be more than one YAML path
    with pytest.raises(AssertionError):
        thor.parse_thorimage_notes(_notes_xml('a.yaml b.yaml'))
