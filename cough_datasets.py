import os
import numpy as np
import random
from random import randint
import torch
import torch.utils.data
import torch.nn.functional as F
from torchaudio import transforms as T
import librosa

import commons
import audio_processing
from utils import load_wav_to_torch
from pretrain_models.utils import split_pad_sample, pre_process_audio_mel_t
from sklearn.utils import shuffle
import pickle as pk

from augmentation import DataAugmentator
from RawBoost import ISD_additive_noise, LnL_convolutive_noise


class SERDatasets(torch.utils.data.Dataset):
    """
    Speech Emotion Recognition Dataset for training and evaluation.
    Returns: (wavname, wav, spk_emb, txt_emb, word_emb, emo_dim, emo_id, spk_id, gender_id)
    """
    def __init__(self, data_numpy: np.ndarray, hparams, model_type: str = "cat", train: bool = True):
        # Shuffle and store data
        self.audiopaths_and_text = shuffle(data_numpy, random_state=20)
        self.hparams = hparams
        self.model_type = model_type
        self.train = train

        # Audio parameters
        self.hop_length = hparams.hop_length
        self.max_wav_value = hparams.max_wav_value
        self.sampling_rate = hparams.sampling_rate
        self.add_noise = hparams.add_noise
        self.max_value_norm = hparams.max_value_norm
        self.saming_length = hparams.saming_length
        self.desired_length = hparams.desired_length
        self.fade_samples_ratio = hparams.fade_samples_ratio
        self.pad_types = hparams.pad_types
        self.mix_audio = hparams.mix_audio
        self.multimask_augment = hparams.multimask_augment

        self.FRAME_LEN = int(self.sampling_rate / 10)  # 
        self.HOP = int(self.FRAME_LEN / 2)  # 50% overlap, meaning 5ms hop length

        # Paths
        self.db_path = hparams.db_path
        self.mean_std_norm = hparams.mean_std_norm
        self.wav_mean, self.wav_std = None, None
        self.nClasses = hparams.emotion_class

        # Augmentation
        self.augment_data = hparams.augment_data
        self.augment_rawboost = hparams.augment_rawboost
        if self.augment_data:
            self.data_augmentator = DataAugmentator(
                None, "/run/media/fourier/Data1/Pras/Interspeech2025/RIRS_NOISES/data_augmentation_noises_labels.tsv",
                None, "/run/media/fourier/Data1/Pras/Interspeech2025/RIRS_NOISES/data_augmentation_rirs_labels.tsv",
                5.5, ["apply_reverb", "add_background_noise"])

        # Normalization
        if self.mean_std_norm:
            with open(f"{self.db_path}/wav_stats.pickle", 'rb') as f:
                self.wav_mean, self.wav_std = pk.load(f)

        # Feature extraction
        # self.wav_transform = None
        # if hparams.acoustic_feature:
        #     if hparams.feature_type == "melspectogram":
        #         self.wav_transform = commons.TacotronSTFT(
        #             hparams.filter_length, hparams.hop_length, hparams.win_length,
        #             hparams.n_mel_channels, hparams.sampling_rate, hparams.mel_fmin,
        #             hparams.mel_fmax
        #         )
        #     else:
        #         raise NotImplementedError("assert not implemented yet")

        # Fade for length normalization
        if self.saming_length:
            fade_samples = int(self.sampling_rate / self.fade_samples_ratio)
            self.fade = T.Fade(fade_in_len=fade_samples,
                               fade_out_len=fade_samples, fade_shape='linear')

        # Mix audio setup
        if self.mix_audio:
            self.probs = [1 / self.nClasses] * self.nClasses

        # Precompute lengths for bucketing
        self._filter()

    def _filter(self):
        """Compute lengths for bucketing and filter audio less than 6 seconds."""
        filtered_data = []
        lengths = []
        
        # Estimate max file size for 6 seconds (rough approximation)
        # Assuming 16-bit audio at sampling_rate
        max_file_size = int(6.0 * self.sampling_rate * 2)  # 2 bytes per sample
        
        for row in self.audiopaths_and_text:
            audio_path = self.db_path + row[0]
            file_size = os.path.getsize(audio_path)
            
            # Rough estimation: if file size suggests < 6 seconds
            if file_size < max_file_size:
                filtered_data.append(row)
                length = file_size // (2 * self.hop_length)
                lengths.append(length)
        
        # Update the dataset with filtered data
        self.audiopaths_and_text = np.array(filtered_data)
        self.lengths = lengths
        
        print(f"Filtered dataset: {len(self.audiopaths_and_text)} files (estimated < 6 seconds)")

    def _mix_audio(self, wav, emo_id):
        r = np.array(random.random())
        eye = np.eye(self.nClasses)
        while True:
            random_class = random.choices(range(self.nClasses), weights=self.probs, k=1)[0]
            if random_class == emo_id:
                continue
            sampled_row = self.audiopaths_and_text[np.random.choice(np.where(self.audiopaths_and_text[:, 1] == random_class)[0])]
            emo_id_rand = sampled_row[1]
            emo_id = (eye[emo_id] * r + eye[emo_id_rand] * (1 - r)).astype(np.float32)
            emo_id = torch.from_numpy(emo_id).unsqueeze(0)
            break

        wav_rand = self.get_audio(self.db_path + sampled_row[0])
        desired_length = wav.shape[-1] / self.sampling_rate
        wav_rand = audio_processing.cut_pad_sample_torchaudio(wav_rand, self.sampling_rate, desired_length, pad_types=self.pad_types)

        sound1 = wav.numpy()
        sound2 = wav_rand.numpy()
        size = min(len(sound1), len(sound2))
        sound1 = sound1[:size]
        sound2 = sound2[:size]

        wav = audio_processing.mix(
            sound1, sound2, r, self.sampling_rate).astype(np.float32)
        wav = torch.from_numpy(wav)
        return wav, emo_id

    def get_mel_text_pair(self, audiopath_and_text):
        """Return all features for a single sample."""
        wavname, emo_id = (
            audiopath_and_text[0], audiopath_and_text[1]
        )

        wav = self.get_audio(self.db_path + wavname)
        if self.mix_audio and self.train:
            wav, emo_id = self._mix_audio(wav, emo_id)
        else:
            eye = np.eye(self.nClasses)
            emo_id = (eye[emo_id]).astype(np.float32)
            emo_id = torch.from_numpy(emo_id).unsqueeze(0)

        # Normalize waveform
        if self.mean_std_norm:
            wav = (wav - self.wav_mean) / (self.wav_std + 1e-6)
        else:
            max_val = torch.max(torch.abs(wav))
            wav = wav / max_val if max_val != 0 else wav

        # Feature transform
        # if self.wav_transform is not None:
        #     wav = self.wav_transform(wav)
        #     if self.multimask_augment:
        #         wav = audio_processing.multi_mask_spectrogram(
        #             wav, tau=24, nu=15, num_masks=2)

        #wav = wav.unsqueeze(0)
        return (wav, emo_id)

    def get_audio(self, filename: str) -> torch.Tensor:
        """Load and optionally augment audio."""
        audio, sampling_rate = load_wav_to_torch(filename)
        if sampling_rate != self.sampling_rate:
            raise ValueError(f"{sampling_rate} SR doesn't match target {self.sampling_rate} SR")
        if self.augment_data and self.train:
            if random.uniform(0, 0.999) > 1 - 0.6:
                try:
                    audio = self.data_augmentator(
                        audio.unsqueeze(0), sampling_rate).squeeze(0)
                except Exception:
                    pass

        original_feature_dtype = audio.dtype
        if self.augment_rawboost and self.train:        
            feature = LnL_convolutive_noise(audio.numpy(), 5, 5, 20, 8000, 100, 1000,
                                            10, 100, 0, 0, 5, 20, sampling_rate)
            feature = ISD_additive_noise(feature, 10, 2)
            if not isinstance(feature, torch.Tensor):
                feature = torch.tensor(feature)
            if feature.dtype != original_feature_dtype:
                feature = feature.to(original_feature_dtype)
            audio = feature
            
        if self.add_noise:
            audio = audio + torch.rand_like(audio)
        if self.max_value_norm:
            audio = audio / self.max_wav_value
        if self.saming_length:
            audio = self.fade(audio.unsqueeze(0))
            audio = audio_processing.cut_pad_sample_torchaudio(audio, self.sampling_rate, self.desired_length, pad_types=self.pad_types).squeeze(0)
        
        # OPERA
        types = 'repeat'
        audio = audio.numpy()
        audio, _ = librosa.effects.trim(audio, frame_length=self.FRAME_LEN, hop_length=self.HOP)
        duration = librosa.get_duration(y=audio, sr=sampling_rate)
        if duration < self.desired_length:
            audio = split_pad_sample([audio, 0,0], self.desired_length, sampling_rate, types)[0][0]
        audio = pre_process_audio_mel_t(audio.squeeze(), f_max=8000)
        audio = torch.tensor(audio, dtype=torch.float) # [116, 64]
        audio = audio.permute(1, 0)
        return audio

    def __getitem__(self, index: int):
        if index % 1000 == 0:
            import gc
            gc.collect()
        return self.get_mel_text_pair(self.audiopaths_and_text[index])

    def __len__(self) -> int:
        return len(self.audiopaths_and_text)


class SERDatasetsCollate():
    """ Zero-pads model inputs and targets based on number of frames per step
    """

    def __init__(self, emotion_class=9):
        self.emotion_class = emotion_class

    def __call__(self, batch):
        """Collate's training batch from normalized text and mel-spectrogram
        PARAMS
        ------
        batch: [text_normalized, mel_normalized]
        """
        input_lengths, ids_sorted_decreasing = torch.sort(
            torch.LongTensor([x[0].size(-1) for x in batch]),
            dim=0, descending=True)
        max_wav_len = input_lengths[0]  # max([x[0].size(1) for x in batch])
        emo_ids = torch.FloatTensor(len(batch), self.emotion_class)

        wav_padded = torch.FloatTensor(len(batch), batch[0][0].size(-2), max_wav_len)
        wav_padded.zero_()
        attention_masks = torch.FloatTensor(len(batch), max_wav_len)
        attention_masks.zero_()

        for i in range(len(ids_sorted_decreasing)):
            wav = batch[ids_sorted_decreasing[i]][0]
            wav_padded[i, :, :wav.size(1)] = wav
            attention_masks[i, :wav.size(1)] = 1

            emo_ids[i, :] = batch[ids_sorted_decreasing[i]][1]

        return wav_padded, attention_masks, emo_ids


class DistributedBucketSampler(torch.utils.data.distributed.DistributedSampler):
    """
    Maintain similar input lengths in a batch.
    Length groups are specified by boundaries.
    Ex) boundaries = [b1, b2, b3] -> any batch is included either {x | b1 < length(x) <=b2} or {x | b2 < length(x) <= b3}.

    It removes samples which are not included in the boundaries.
    Ex) boundaries = [b1, b2, b3] -> any x s.t. length(x) <= b1 or length(x) > b3 are discarded.
    """

    def __init__(self, dataset, batch_size, boundaries, num_replicas=None, rank=None, shuffle=True):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        self.lengths = dataset.lengths
        self.batch_size = batch_size
        self.boundaries = boundaries

        self.buckets, self.num_samples_per_bucket = self._create_buckets()
        self.total_size = sum(self.num_samples_per_bucket)
        self.num_samples = self.total_size // self.num_replicas

    def _create_buckets(self):
        buckets = [[] for _ in range(len(self.boundaries) - 1)]
        for i in range(len(self.lengths)):
            length = self.lengths[i]
            idx_bucket = self._bisect(length)
            if idx_bucket != -1:
                buckets[idx_bucket].append(i)

        for i in range(len(buckets) - 1, 0, -1):
            if len(buckets[i]) == 0:
                buckets.pop(i)
                self.boundaries.pop(i+1)

        num_samples_per_bucket = []
        for i in range(len(buckets)):
            len_bucket = len(buckets[i])
            total_batch_size = self.num_replicas * self.batch_size
            rem = (total_batch_size - (len_bucket %
                   total_batch_size)) % total_batch_size
            num_samples_per_bucket.append(len_bucket + rem)
        return buckets, num_samples_per_bucket

    def __iter__(self):
        # deterministically shuffle based on epoch
        g = torch.Generator()
        g.manual_seed(self.epoch)

        indices = []
        if self.shuffle:
            for bucket in self.buckets:
                indices.append(torch.randperm(
                    len(bucket), generator=g).tolist())
        else:
            for bucket in self.buckets:
                indices.append(list(range(len(bucket))))

        batches = []
        for i in range(len(self.buckets)):
            bucket = self.buckets[i]
            len_bucket = len(bucket)
            ids_bucket = indices[i]
            num_samples_bucket = self.num_samples_per_bucket[i]

            # add extra samples to make it evenly divisible
            rem = num_samples_bucket - len_bucket
            ids_bucket = ids_bucket + ids_bucket * \
                (rem // len_bucket) + ids_bucket[:(rem % len_bucket)]

            # subsample
            ids_bucket = ids_bucket[self.rank::self.num_replicas]

            # batching
            for j in range(len(ids_bucket) // self.batch_size):
                batch = [bucket[idx] for idx in ids_bucket[j *
                                                           self.batch_size:(j+1)*self.batch_size]]
                batches.append(batch)

        if self.shuffle:
            batch_ids = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in batch_ids]
        self.batches = batches

        assert len(self.batches) * self.batch_size == self.num_samples
        return iter(self.batches)

    def _bisect(self, x, lo=0, hi=None):
        if hi is None:
            hi = len(self.boundaries) - 1

        if hi > lo:
            mid = (hi + lo) // 2
            if self.boundaries[mid] < x and x <= self.boundaries[mid+1]:
                return mid
            elif x <= self.boundaries[mid]:
                return self._bisect(x, lo, mid)
            else:
                return self._bisect(x, mid + 1, hi)
        else:
            return -1

    def __len__(self):
        return self.num_samples // self.batch_size


class SERSubmitDatasets(torch.utils.data.Dataset):
    def __init__(self, data_numpy, hparams, model_type="cat"):
        # FileName 	EmoAct 	EmoVal 	EmoDom 	SpkrID 	EmoClassCode
        self.audiopaths_and_text = shuffle(data_numpy, random_state=20)
        self.hop_length = hparams.hop_length
        self.max_wav_value = hparams.max_wav_value
        self.sampling_rate = hparams.sampling_rate
        self.add_noise = hparams.add_noise
        self.max_value_norm = hparams.max_value_norm
        self.saming_length = hparams.saming_length
        self.desired_length = hparams.desired_length
        self.fade_samples_ratio = hparams.fade_samples_ratio
        self.pad_types = hparams.pad_types

        self.spk_embeds_path = hparams.spk_embeds_path
        self.txt_embeds_path = hparams.txt_embeds_path
        self.audio_path = hparams.audio_path
        self.mean_std_norm = hparams.mean_std_norm
        self.db_path = hparams.db_path
        self.wav_mean, self.wav_std = None, None
        self.vocabs = None
        self.model_type = model_type

        self.augment_data = hparams.augment_data
        # if self.mean_std_norm:
        # with open(f"{self.db_path}/{hparams.norm_file}", 'rb') as f:
        #     self.wav_mean, self.wav_std = pk.load(f)
        #     print("Loaded Norm Stats")

        self.wav_transform = None
        if hparams.acoustic_feature:
            if hparams.feature_type == "mfcc":
                self.wav_transform = T.MFCC(sample_rate=hparams.sampling_rate, n_mfcc=13,
                                            melkwargs={"n_fft": hparams.win_length, "hop_length": hparams.hop_length,
                                                       "n_mels": hparams.n_mel_channels, "window_fn": torch.hann_window,
                                                       "power": 2.0, "center": True, "normalized": False})
            elif hparams.feature_type == "melspectogram":
                self.wav_transform = commons.TacotronSTFT(
                    hparams.filter_length, hparams.hop_length, hparams.win_length,
                    hparams.n_mel_channels, hparams.sampling_rate, hparams.mel_fmin,
                    hparams.mel_fmax)

        if self.saming_length:
            fade_samples = int(self.sampling_rate / self.fade_samples_ratio)
            self.fade = T.Fade(fade_in_len=fade_samples,
                               fade_out_len=fade_samples, fade_shape='linear')

        self._filter()
        # random.seed(1234)
        # random.shuffle(self.audiopaths_and_text)

    def _filter(self):
        lengths = []
        for audiopath_and_text in self.audiopaths_and_text:
            audiopath = self.audio_path + audiopath_and_text[0]
            lengths.append(os.path.getsize(audiopath) // (2 * self.hop_length))
        self.lengths = lengths

    def get_mel_text_pair(self, audiopath_and_text):
        wavname = audiopath_and_text[0]
        wav = self.get_audio(self.audio_path + wavname)

        filename = wavname.split(".")[0]
        # torch.Tensor(np.load(f"{self.spk_embeds_path}/{filename}.npy"))
        spk_emb = torch.zeros(512)
        # torch.Tensor(np.load(f"{self.txt_embeds_path}/{filename}.npy"))
        txt_emb = torch.zeros(56)
        return (wavname, wav, spk_emb, txt_emb)

    def get_audio(self, filename):
        audio, sampling_rate = load_wav_to_torch(filename)
        if sampling_rate != self.sampling_rate:
            raise ValueError("{} SR doesn't match target {} SR".format(
                sampling_rate, self.sampling_rate))

        if self.add_noise:
            audio = audio + torch.rand_like(audio)

        if self.max_value_norm:
            audio = audio / self.max_wav_value

        if self.saming_length:
            audio = self.fade(audio.unsqueeze(0))
            audio = audio_processing.cut_pad_sample_torchaudio(
                audio, self.sampling_rate, self.desired_length, pad_types=self.pad_types).squeeze(0)

        max_val = torch.max(torch.abs(audio))
        audio = audio / max_val if max_val != 0 else audio

        if self.wav_transform != None:
            audio = self.wav_transform(audio)  # [80, 224]
        else:
            audio = audio.unsqueeze(0)

        return audio

    def __getitem__(self, index):
        return self.get_mel_text_pair(self.audiopaths_and_text[index])

    def __len__(self):
        return len(self.audiopaths_and_text)


class SERSubmitDatasetsCollate():
    """ Zero-pads model inputs and targets based on number of frames per step
    """

    def __init__(self, n_frames_per_step=1):
        self.n_frames_per_step = n_frames_per_step

    def __call__(self, batch):
        """Collate's training batch from normalized text and mel-spectrogram
        PARAMS
        ------
        batch: [text_normalized, mel_normalized]
        """
        wav_name = []
        max_wav_len = max([x[1].size(1) for x in batch])
        max_txt_len = max([x[3].size(0) for x in batch])

        spk_embeds = torch.FloatTensor(len(batch), 512)

        wav_padded = torch.FloatTensor(len(batch), 1, max_wav_len)
        wav_padded.zero_()
        attention_masks = torch.FloatTensor(len(batch), max_wav_len)
        attention_masks.zero_()

        txt_embeds = torch.FloatTensor(len(batch), max_txt_len)
        txt_embeds.zero_()
        txt_mask = torch.FloatTensor(len(batch), max_txt_len)
        txt_mask.zero_()

        for i in range(len(batch)):
            wav_name.append(batch[i][0])
            wav = batch[i][1]
            wav_padded[i, :, :wav.size(1)] = wav
            attention_masks[i, :wav.size(1)] = 1

            spk_embeds[i, :] = batch[i][2]

            txt_embed = batch[i][3]
            txt_embeds[i, :txt_embed.size(0)] = txt_embed
            txt_mask[i, :txt_embed.size(0)] = 1

        return wav_name, wav_padded, attention_masks, spk_embeds, txt_embeds, txt_mask
