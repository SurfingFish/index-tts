import os
import platform
import re
import time
import sentencepiece as spm
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from omegaconf import OmegaConf

from tools.common import i18n
from indextts.BigVGAN.models import BigVGAN as Generator
from indextts.gpt.model import UnifiedVoice
from indextts.utils.checkpoint import load_checkpoint
from indextts.utils.feature_extractors import MelSpectrogramFeatures
from indextts.utils.common import tokenize_by_CJK_char
from indextts.vqvae.xtts_dvae import DiscreteVAE

from indextts.utils.front import TextNormalizer

class IndexTTS:
    def __init__(self, cfg_path='checkpoints/config.yaml', model_dir='checkpoints', is_fp16=True, device=None, max_prompt_seconds=10.0):
        """
        Args:
            cfg_path (str): path to the config file.
            model_dir (str): path to the model directory.
            is_fp16 (bool): whether to use fp16.
            device (str): device to use (e.g., 'cuda:0', 'cpu'). If None, it will be set automatically based on the availability of CUDA or MPS.
        """
        if device is not None:
            self.device = device
            self.is_fp16 = False if device == 'cpu' else is_fp16
        elif torch.cuda.is_available():
            self.device = 'cuda:0'
            self.is_fp16 = is_fp16
        elif torch.mps.is_available():
            self.device = 'mps'
            self.is_fp16 = is_fp16
        else:
            self.device = 'cpu'
            self.is_fp16 = False
            print(">> Be patient, it may take a while to run in CPU mode.")

        self.cfg = OmegaConf.load(cfg_path)
        self.model_dir = model_dir
        self.max_prompt_seconds = max_prompt_seconds
        self.dtype = torch.float16 if self.is_fp16 else None
        self.stop_mel_token = self.cfg.gpt.stop_mel_token
        self.use_deepspeed = self._should_use_deepspeed()

        self.dvae = DiscreteVAE(**self.cfg.vqvae)
        self.dvae_path = os.path.join(self.model_dir, self.cfg.dvae_checkpoint)
        load_checkpoint(self.dvae, self.dvae_path)
        self.dvae = self.dvae.to(self.device)
        if self.is_fp16:
            self.dvae.eval().half()
        else:
            self.dvae.eval()
        print(">> vqvae weights restored from:", self.dvae_path)
        self.gpt = UnifiedVoice(**self.cfg.gpt)
        self.gpt_path = os.path.join(self.model_dir, self.cfg.gpt_checkpoint)
        load_checkpoint(self.gpt, self.gpt_path)
        self.gpt = self.gpt.to(self.device)
        if self.is_fp16:
            self.gpt.eval().half()
        else:
            self.gpt.eval()
        print(">> GPT weights restored from:", self.gpt_path)
        self.gpt.post_init_gpt2_config(
            use_deepspeed=self.use_deepspeed,
            kv_cache=self.is_fp16,
            half=self.is_fp16,
        )

        self.bigvgan = Generator(self.cfg.bigvgan)
        self.bigvgan_path = os.path.join(self.model_dir, self.cfg.bigvgan_checkpoint)
        vocoder_dict = torch.load(self.bigvgan_path, map_location='cpu')
        self.bigvgan.load_state_dict(vocoder_dict['generator'])
        self.bigvgan = self.bigvgan.to(self.device)
        self.bigvgan.eval()
        print(">> bigvgan weights restored from:", self.bigvgan_path)
        self.bpe_path = os.path.join(self.model_dir, self.cfg.dataset['bpe_model'])
        self.tokenizer = spm.SentencePieceProcessor()
        self.tokenizer.load(self.bpe_path)
        self.mel_extractor = MelSpectrogramFeatures()
        self._cond_mel_cache = {}
        self.normalizer = TextNormalizer()
        self.normalizer.load()
        print(">> TextNormalizer loaded")

    def _get_cond_mel(self, audio_prompt: str) -> torch.Tensor:
        abs_path = os.path.abspath(audio_prompt)
        try:
            st = os.stat(abs_path)
            cache_key = (abs_path, st.st_mtime_ns, st.st_size)
        except OSError:
            cache_key = None

        if cache_key and cache_key in self._cond_mel_cache:
            return self._cond_mel_cache[cache_key]

        audio, sr = torchaudio.load(audio_prompt)
        audio = torch.mean(audio, dim=0, keepdim=True)
        if audio.shape[0] > 1:
            audio = audio[0].unsqueeze(0)
        if sr != 24000:
            audio = torchaudio.transforms.Resample(sr, 24000)(audio)
        max_prompt_samples = int(24000 * self.max_prompt_seconds)
        if audio.shape[-1] > max_prompt_samples:
            prompt_seconds = audio.shape[-1] / 24000
            print(f">> Prompt audio is too long ({prompt_seconds:.2f}s). Truncating to {self.max_prompt_seconds:.1f}s for conditioning.")
            audio = audio[:, :max_prompt_samples]
        cond_mel = self.mel_extractor(audio).to(self.device)
        if cache_key:
            if len(self._cond_mel_cache) >= 16:
                self._cond_mel_cache.pop(next(iter(self._cond_mel_cache)))
            self._cond_mel_cache[cache_key] = cond_mel
        return cond_mel

    def _should_use_deepspeed(self):
        if not self.is_fp16 or not torch.cuda.is_available():
            return False
        if platform.system() == "Windows":
            print(">> Deepspeed is disabled on Windows for compatibility.")
            return False
        return True

    def preprocess_text(self, text):
        # chinese_punctuation = "，。！？；：“”‘’（）【】《》"
        # english_punctuation = ",.!?;:\"\"''()[]<>"
        #
        # # 创建一个映射字典
        # punctuation_map = str.maketrans(chinese_punctuation, english_punctuation)

        # 使用translate方法替换标点符号
        # return text.translate(punctuation_map)
        return self.normalizer.infer(text)

    def remove_long_silence(self, codes: torch.Tensor, silent_token=52, max_consecutive=30):
        code_lens = []
        codes_list = []
        device = codes.device
        dtype = codes.dtype
        isfix = False
        for i in range(0, codes.shape[0]):
            code = codes[i]
            if self.cfg.gpt.stop_mel_token not in code:
                code_lens.append(len(code))
                len_ = len(code)
            else:
                # len_ = code.cpu().tolist().index(8193)+1
                len_ = (code == self.stop_mel_token).nonzero(as_tuple=False)[0] + 1
                len_ = len_ - 2

            count = torch.sum(code == silent_token).item()
            if count > max_consecutive:
                code = code.cpu().tolist()
                ncode = []
                n = 0
                for k in range(0, len_):
                    if code[k] != silent_token:
                        ncode.append(code[k])
                        n = 0
                    elif code[k] == silent_token and n < 10:
                        ncode.append(code[k])
                        n += 1
                    # if (k == 0 and code[k] == 52) or (code[k] == 52 and code[k-1] == 52):
                    #    n += 1
                len_ = len(ncode)
                ncode = torch.LongTensor(ncode)
                codes_list.append(ncode.to(device, dtype=dtype))
                isfix = True
                #codes[i] = self.stop_mel_token
                #codes[i, 0:len_] = ncode
            else:
                codes_list.append(codes[i])
            code_lens.append(len_)

        codes = pad_sequence(codes_list, batch_first=True) if isfix else codes[:, :-2]
        code_lens = torch.LongTensor(code_lens).to(device, dtype=dtype)
        return codes, code_lens

    def infer(self, audio_prompt, text, output_path, temperature=1.0, num_beams=3, length_penalty=0.0, top_p=0.8, top_k=30, repetition_penalty=10.0, max_mel_tokens=600, verbose=False):
        text = self.preprocess_text(text)
        cond_mel = self._get_cond_mel(audio_prompt)
        auto_conditioning = cond_mel
        cond_mel_lengths = torch.tensor([auto_conditioning.shape[-1]], device=self.device)
        cond_mel_t = auto_conditioning.transpose(1, 2)

        punctuation = ["!", "?", ".", ";", "！", "？", "。", "；"]
        pattern = r"(?<=[{0}])\s*".format("".join(punctuation))
        sentences = [i for i in re.split(pattern, text) if i.strip() != ""]

        autoregressive_batch_size = 1
        sampling_rate = 24000
        wavs = []
        start_time = time.time()

        with torch.inference_mode():
            for sent in sentences:
                cleand_text = tokenize_by_CJK_char(sent)
                text_tokens = torch.IntTensor(self.tokenizer.encode(cleand_text)).unsqueeze(0).to(self.device)
                if verbose:
                    print(f"sent={sent} | tokens={text_tokens.shape[-1]}")

                with torch.amp.autocast(self.device, enabled=self.dtype is not None, dtype=self.dtype):
                    gen_kwargs = dict(
                        cond_mel_lengths=cond_mel_lengths,
                        do_sample=True,
                        top_p=top_p,
                        top_k=top_k,
                        temperature=temperature,
                        num_return_sequences=autoregressive_batch_size,
                        num_beams=num_beams,
                        repetition_penalty=repetition_penalty,
                        max_generate_length=max_mel_tokens,
                    )
                    if num_beams > 1:
                        gen_kwargs["length_penalty"] = length_penalty
                    codes = self.gpt.inference_speech(auto_conditioning, text_tokens, **gen_kwargs)
                codes, code_lens = self.remove_long_silence(codes, silent_token=52, max_consecutive=30)

                with torch.amp.autocast(self.device, enabled=self.dtype is not None, dtype=self.dtype):
                    latent = self.gpt(
                        auto_conditioning,
                        text_tokens,
                        torch.tensor([text_tokens.shape[-1]], device=text_tokens.device),
                        codes,
                        code_lens * self.gpt.mel_length_compression,
                        cond_mel_lengths=cond_mel_lengths,
                        return_latent=True,
                        clip_inputs=False,
                    )
                    wav, _ = self.bigvgan(latent, cond_mel_t)
                    wav = wav.squeeze(1).cpu()

                wav = 32767 * wav
                torch.clip_(wav, -32767.0, 32767.0)
                wavs.append(wav)

        elapsed_time = time.time() - start_time
        wav = torch.cat(wavs, dim=1)
        torchaudio.save(output_path, wav.type(torch.int16), sampling_rate)
        print(f">> inference done ({elapsed_time:.2f}s, beams={num_beams}) -> {output_path}")
        return output_path

    def infer_fast(
        self,
        audio_prompt,
        text,
        output_path,
        temperature=0.72,
        top_p=0.78,
        top_k=25,
        repetition_penalty=10.0,
        max_mel_tokens=600,
    ):
        """Fast single-beam nucleus sampling path with cached conditioning and stabilized sampling."""
        return self.infer(
            audio_prompt,
            text,
            output_path,
            temperature=temperature,
            num_beams=1,
            length_penalty=0.0,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            max_mel_tokens=max_mel_tokens,
        )

    def infer_batch(
        self,
        audio_prompt,
        texts,
        output_paths,
        batch_size=5,
        max_len_diff=10,
        temperature=0.72,
        num_beams=1,
        top_p=0.78,
        top_k=25,
        repetition_penalty=10.0,
        max_mel_tokens=600,
    ):
        """True multi-sentence GPU batched inference with tight length bucketing and stabilized sampling."""
        assert len(texts) == len(output_paths)
        if not texts:
            return []
        if len(texts) == 1:
            self.infer(
                audio_prompt,
                texts[0],
                output_paths[0],
                temperature=temperature,
                num_beams=num_beams,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                max_mel_tokens=max_mel_tokens,
            )
            return list(output_paths)

        start_time = time.time()
        cond_mel = self._get_cond_mel(audio_prompt)
        cond_mel_lengths = torch.tensor([cond_mel.shape[-1]], device=self.device)
        cond_mel_t = cond_mel.transpose(1, 2)
        sampling_rate = 24000

        # Prepare tokenized tensors for all sentences
        items = []
        for orig_idx, (raw_text, out_path) in enumerate(zip(texts, output_paths)):
            norm_text = self.preprocess_text(raw_text)
            cleand = tokenize_by_CJK_char(norm_text)
            toks = torch.IntTensor(self.tokenizer.encode(cleand)).unsqueeze(0).to(self.device)
            items.append((orig_idx, toks, out_path))

        # Sort by token length and group into tight length buckets (max_tok_len - min_tok_len <= max_len_diff)
        items.sort(key=lambda x: x[1].shape[-1])
        effective_batch_size = max(1, int(batch_size))
        batches = []
        cur_batch = []
        cur_min_len = None
        for item in items:
            tok_len = item[1].shape[-1]
            if not cur_batch:
                cur_batch = [item]
                cur_min_len = tok_len
            elif len(cur_batch) < effective_batch_size and (tok_len - cur_min_len) <= max_len_diff:
                cur_batch.append(item)
            else:
                batches.append(cur_batch)
                cur_batch = [item]
                cur_min_len = tok_len
        if cur_batch:
            batches.append(cur_batch)

        gen_kwargs = dict(
            cond_mel_lengths=cond_mel_lengths,
            do_sample=True,
            top_p=top_p,
            top_k=top_k,
            temperature=temperature,
            num_beams=num_beams,
            repetition_penalty=repetition_penalty,
            max_generate_length=max_mel_tokens,
        )
        if num_beams > 1:
            gen_kwargs["length_penalty"] = 0.0

        with torch.inference_mode():
            for chunk in batches:
                tok_list = [x[1] for x in chunk]

                with torch.amp.autocast(self.device, enabled=self.dtype is not None, dtype=self.dtype):
                    batch_codes = self.gpt.inference_speech_batch(cond_mel, tok_list, **gen_kwargs)

                # Decode each sentence's codes cleanly through remove_long_silence -> GPT latent -> BigVGAN2
                for local_i, (_, text_tokens, out_path) in enumerate(chunk):
                    row = batch_codes[local_i : local_i + 1]
                    eos_pos = (row[0] == self.stop_mel_token).nonzero(as_tuple=False)
                    if eos_pos.numel() > 0:
                        row = row[:, : int(eos_pos[0].item()) + 1]

                    codes, code_lens = self.remove_long_silence(row, silent_token=52, max_consecutive=30)
                    if codes.shape[-1] == 0:
                        codes = row[:, :1]
                        code_lens = torch.tensor([1], device=self.device, dtype=codes.dtype)

                    with torch.amp.autocast(self.device, enabled=self.dtype is not None, dtype=self.dtype):
                        latent = self.gpt(
                            cond_mel,
                            text_tokens,
                            torch.tensor([text_tokens.shape[-1]], device=self.device),
                            codes,
                            code_lens * self.gpt.mel_length_compression,
                            cond_mel_lengths=cond_mel_lengths,
                            return_latent=True,
                            clip_inputs=False,
                        )
                        wav, _ = self.bigvgan(latent, cond_mel_t)
                        wav = wav.squeeze(1).cpu()

                    wav = 32767 * wav
                    torch.clip_(wav, -32767.0, 32767.0)
                    torchaudio.save(out_path, wav.type(torch.int16), sampling_rate)

        elapsed = time.time() - start_time
        print(f">> batch inference done ({elapsed:.2f}s for {len(texts)} sentences, batch_size={batch_size}, beams={num_beams})")
        return list(output_paths)


if __name__ == "__main__":
    prompt_wav="test_data/00000.wav"
    #text="晕 XUAN4 是 一 种 GAN3 觉"
    #text='大家好，我现在正在bilibili 体验 ai 科技，说实话，来之前我绝对想不到！AI技术已经发展到这样匪夷所思的地步了！'
    text="There is a vehicle arriving in dock number 7?"

    tts = IndexTTS(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", is_fp16=True)
    tts.infer(audio_prompt=prompt_wav, text=text, output_path="gen.wav")
