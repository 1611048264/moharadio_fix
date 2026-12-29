/* Windows Media Foundation universal audio-to-16bit-WAV decoder helper.
 * Compiles with MinGW-w64 GCC:
 *   gcc -O2 -municode wmf_audio_decode.c -lmfplat -lmfreadwrite -lmfuuid -lole32 -o wmf_audio_decode.exe
 */
#define COBJMACROS
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

#pragma pack(push, 1)
typedef struct {
    char riff[4];
    uint32_t overall_size;
    char wave[4];
    char fmt_chunk_marker[4];
    uint32_t length_of_fmt;
    uint16_t format_type;
    uint16_t channels;
    uint32_t sample_rate;
    uint32_t byterate;
    uint16_t block_align;
    uint16_t bits_per_sample;
    char data_chunk_header[4];
    uint32_t data_size;
} wav_header_t;
#pragma pack(pop)

int wmain(int argc, wchar_t **argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: wmf_audio_decode <input_media> <output.wav>\n");
        return 1;
    }
    HRESULT hr = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);
    if (FAILED(hr)) return 2;
    hr = MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET);
    if (FAILED(hr)) {
        CoUninitialize();
        return 2;
    }

    IMFSourceReader *reader = NULL;
    hr = MFCreateSourceReaderFromURL(argv[1], NULL, &reader);
    if (FAILED(hr) || !reader) {
        fprintf(stderr, "MFCreateSourceReaderFromURL failed: 0x%08lx\n", (unsigned long)hr);
        MFShutdown();
        CoUninitialize();
        return 3;
    }

    IMFMediaType *pcm_type = NULL;
    MFCreateMediaType(&pcm_type);
    IMFMediaType_SetGUID(pcm_type, &MF_MT_MAJOR_TYPE, &MFMediaType_Audio);
    IMFMediaType_SetGUID(pcm_type, &MF_MT_SUBTYPE, &MFAudioFormat_PCM);
    IMFMediaType_SetUINT32(pcm_type, &MF_MT_AUDIO_BITS_PER_SAMPLE, 16);

    hr = IMFSourceReader_SetCurrentMediaType(
        reader, (DWORD)MF_SOURCE_READER_FIRST_AUDIO_STREAM, NULL, pcm_type);
    IMFMediaType_Release(pcm_type);
    if (FAILED(hr)) {
        fprintf(stderr, "SetCurrentMediaType(PCM16) failed: 0x%08lx\n", (unsigned long)hr);
        IMFSourceReader_Release(reader);
        MFShutdown();
        CoUninitialize();
        return 4;
    }

    IMFMediaType *out_type = NULL;
    IMFSourceReader_GetCurrentMediaType(
        reader, (DWORD)MF_SOURCE_READER_FIRST_AUDIO_STREAM, &out_type);
    UINT32 channels = 1, sample_rate = 48000, bits = 16;
    IMFMediaType_GetUINT32(out_type, &MF_MT_AUDIO_NUM_CHANNELS, &channels);
    IMFMediaType_GetUINT32(out_type, &MF_MT_AUDIO_SAMPLES_PER_SECOND, &sample_rate);
    IMFMediaType_GetUINT32(out_type, &MF_MT_AUDIO_BITS_PER_SAMPLE, &bits);
    IMFMediaType_Release(out_type);

    FILE *fp = _wfopen(argv[2], L"wb");
    if (!fp) {
        fprintf(stderr, "Cannot open output WAV\n");
        IMFSourceReader_Release(reader);
        MFShutdown();
        CoUninitialize();
        return 5;
    }

    wav_header_t hdr = {
        {'R', 'I', 'F', 'F'}, 0, {'W', 'A', 'V', 'E'},
        {'f', 'm', 't', ' '}, 16, 1, (uint16_t)channels, sample_rate,
        sample_rate * channels * (bits / 8),
        (uint16_t)(channels * (bits / 8)), (uint16_t)bits,
        {'d', 'a', 't', 'a'}, 0
    };
    fwrite(&hdr, sizeof(hdr), 1, fp);

    uint32_t total_bytes = 0;
    for (;;) {
        DWORD flags = 0;
        IMFSample *sample = NULL;
        hr = IMFSourceReader_ReadSample(
            reader, (DWORD)MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, NULL, &flags, NULL, &sample);
        if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) {
            if (sample) IMFSample_Release(sample);
            break;
        }
        if (sample) {
            IMFMediaBuffer *buf = NULL;
            if (SUCCEEDED(IMFSample_ConvertToContiguousBuffer(sample, &buf))) {
                BYTE *ptr = NULL;
                DWORD len = 0;
                if (SUCCEEDED(IMFMediaBuffer_Lock(buf, &ptr, NULL, &len))) {
                    fwrite(ptr, 1, len, fp);
                    total_bytes += len;
                    IMFMediaBuffer_Unlock(buf);
                }
                IMFMediaBuffer_Release(buf);
            }
            IMFSample_Release(sample);
        }
    }

    hdr.data_size = total_bytes;
    hdr.overall_size = total_bytes + (uint32_t)sizeof(wav_header_t) - 8U;
    fseek(fp, 0, SEEK_SET);
    fwrite(&hdr, sizeof(hdr), 1, fp);
    fclose(fp);

    IMFSourceReader_Release(reader);
    MFShutdown();
    CoUninitialize();
    return 0;
}
