import math
from typing import Optional, Sequence, Tuple, Union, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange, repeat
from torch.nn.utils.rnn import pack_padded_sequence, unpack_sequence, pad_sequence
from pytorch_med_imaging.networks.layers import PositionalEncoding, NormLayers
import torchio as tio


class LSTM_rater(nn.Module):
    r"""A specialized LSTM-based module for rating sequences based on deep features of each slice.

    This module operates in two stages:
    - `stage_1`: Inspects the entire stack of features and returns the output directly.
    - `stage_2`: Inspects the entire stack, generating predictions and confidence scores for each slice.
      Starting from the middle slice, it scans either upwards or downwards until the confidence score
      reaches a specified threshold for a consecutive number of times.

    Optionally, the module can record predictions, confidence scores, and their corresponding slice indices.
    The records are stored in a list of tensors, each containing the prediction, direction of scan, and slice index.

    This module also offers to record the predicted score, confidence score and which slice they are deduced. The
    playback are stored in the format:
        [(torch.Tensor([prediction, direction, slice_index]),  # data 1
         (torch.Tensor([prediction, direction, slice_index]),  # data 2
         ...]

    Args:
        in_ch (int):
            Number of input channels (features) for the LSTM.
        embed_ch (int, optional):
            Number of embedding channels for the LSTM. Default is 1024.
        out_ch (int, optional):
            Number of output channels for the final linear layer. Default is 2.
        record (bool, optional):
            If set to True, records the prediction and confidence score of each slice. Default is False.
        iter_limit (int, optional):
            Limit on the number of iterations for scanning in `stage_2`. Default is 5.
        dropout (float, optional):
            Dropout rate used in LSTM and the dropout layer in the output stage. Default is 0.2.
        bidirectional (bool, optional):
            If set to True, uses a bidirectional LSTM. Default is False.
        sum_slices (int, optional):
            Number of consecutive slices to sum for producing the final output. Default is 3.

    Attributes:
        cls_token (torch.nn.Parameter):
            Learnable parameter that represents classification instruction.
        play_back (list):
            List to store playback information if recording is enabled.
        _mode (torch.IntTensor):
            Operational mode of the module, stored as a buffer.
        _embed_ch (torch.IntTensor):
            Number of embedding channels, stored as a buffer.
        _bidirectional (torch.IntTensor):
            Indicates if the LSTM is bidirectional, stored as a buffer.

    Example:
        >>> lstm_rater = LSTM_rater(in_ch=128, record=True)
        >>> input_tensor = torch.randn(1, 10, 128)  # (batch size, sequence length, features)
        >>> output = lstm_rater(input_tensor)
        >>> print(output.shape)
        torch.Size([1, 2])
        >>> print(lstm_rater.play_back)
        [torch.Tensor([...]), ...]
    """
    def __init__(
            self,
            in_ch           : int,
            embed_ch        : Optional[int]   = 1024,
            out_ch          : Optional[int]   = 2,
            record          : Optional[bool]  = False,
            iter_limit      : Optional[int]   = 5,
            dropout         : Optional[float] = 0.2,
            bidirectional   : Optional[bool]  = False,
            sum_slices      : Optional[int]   = 3,
    ) -> None:
        super(LSTM_rater, self).__init__()
        # Batch size should be 1
        # self.lstm_reviewer = nn.LSTM(in_ch, embeded, batch_first=True, bias=True)
        self._out_ch = out_ch
        self._sum_slices = sum_slices

        # define dropout
        self.dropout = nn.Dropout(p=dropout)

        # define FC
        fc_chan = embed_ch * self._sum_slices
        self.out_fc = nn.Sequential(
            nn.LayerNorm(fc_chan),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(fc_chan, out_ch)
        )

        # define LSTM
        lstm_in_ch = in_ch
        self.lstm_norm = NormLayers.PaddedLayerNorm(lstm_in_ch)
        self.lstm = nn.LSTM(lstm_in_ch, embed_ch, bidirectional=bidirectional, num_layers=2, batch_first=True,
                            dropout=dropout)

        # for playback
        self.play_back = []

        # other settings
        self.iter_limit = iter_limit
        self._RECORD_ON = record
        self.register_buffer('_mode', torch.IntTensor([1])) # let it save the state too
        self.register_buffer('_embed_ch', torch.IntTensor([embed_ch]))
        self.register_buffer('_bidirectional', torch.IntTensor([bidirectional]))

    @property
    def RECORD_ON(self):
        return self._RECORD_ON

    @RECORD_ON.setter
    def RECORD_ON(self, r):
        self._RECORD_ON = r

    def forward(self,
                x: torch.Tensor,
                seq_length: Union[torch.Tensor, list]) -> torch.Tensor:
        """Processes the input tensor using an LSTM network.

        This method takes an input tensor `x` and its sequence lengths, processes it through an LSTM after
        normalization and dropout, and then applies a fully connected layer to generate output for each sequence.
        Optionally it can concatenate predictions from a CNN model if provided.

        .. mermaid::

        .. note::
            - If :attr:`sum_slices` is not 0, the output will be
            For example, if you have an encoded sequence [1, 2, 3, 4, 5], it will be stacked with rolling into
                [[1, 2, 3, 4, 5],
                 [2, 3, 4, 5, 1],
                 [3, 4, 5, 1, 2]
            This will then be flattened for out_fc to generate the output.

        Args:
            x (torch.Tensor):
                Input tensor of the encoded slice, with dimensions (B, S, C) where B is the batch size, S is the sequence
                length (number of slices), and C is the number of channels.
            seq_length (torch.Tensor|list):
                Sequence lengths for each batch element, indicating the actual number of slices in each sequence
                before padding. For instance, for an input tensor padded to (3, 15, C), the sequence lengths might
                be [10, 13, 15] representing the original number of slices in each sequence.

        Returns:
            torch.Tensor:
                The output tensor after processing through LSTM and fully connected layer. The output tensor has
                the dimensions (B, S', out_channels), where B is the batch size, S' is the sequence length adjusted
                for the fully connected layer processing, and out_channels is the number of output channels from
                the fully connected layer. The output tensor is padded back to the maximum sequence length in the batch.

        Raises:
            ValueError: If `seq_length` is neither a tensor nor a list.
        """
        # required input size: (B x S x C)
        num_slice = x.shape[1]

        if isinstance(seq_length, (list, tuple)):
            seq_length = torch.Tensor(seq_length)

        # norm expects (B x S x C)
        x = self.lstm_norm(x, seq_length=seq_length)

        x = pack_padded_sequence(self.dropout(x), seq_length, batch_first=True, enforce_sorted=False)
        # !note that bidirectional LSTM reorders reverse direction run of `output` (`_o`) already
        _o, (_h, _c) = self.lstm(x)
        unpacked_o = unpack_sequence(_o) # convert back into tensors, _o = list of B x (S x C)
        o = []
        for s in unpacked_o:
            # s: (S x C) -> (S x sum_slices x C) -> ss: (S - [sum_slice - 1] x sum_slice x C)
            ss = torch.stack([torch.roll(s, -j, 0) for j in range(self._sum_slices)], dim=1)
            ss = rearrange(ss, 'b s c -> b (s c)')[:-self._sum_slices + 1]
            risk_curve = self.out_fc(ss) # risk_curve: (S - [sum_slice - 1] x out_ch)
            o.append(risk_curve)
            if self._RECORD_ON and not self.training:
                # Index of input already starts from 1, and sum_slice takes also extra slices.
                risk_curve_index = torch.arange(len(risk_curve)) + (self._sum_slices - 1) // 2 + 1
                lstm_pb = torch.concat([risk_curve.view(-1, self._out_ch).cpu(),  # 1st ch: lstm_pred; 2nd_ch: weight
                                        risk_curve_index.view(-1, 1),       # index of representing slice
                                        torch.zeros(len(risk_curve)).view(-1, 1)], dim=1)
                self.play_back.append(lstm_pb)

        self.current_seq_len = [s.shape[0] for s in o]
        o = pad_sequence(o, batch_first=True) # note that this lead to trailing zeros
        return o

    def clean_playback(self) -> None:
        self.play_back.clear()

    def get_playback(self) -> list:
        r"""Return the playback list if :attr:`_RECORD_ON` is set to ``True`` during :func:`forward`.

        Each forward() call will add one element to ``self.play_back``, the elements should all be torch tensors
        that has the structure of (B x C x 1), where B is the mini-batch size. Note that the last elements might have
        a different B.

        Returns:
            list
        """
        return self.play_back


class Transformer_rater(nn.Module):
    r"""This Transformer rater is a Transformer encoder that accepts (B x L x C) input and output (B x L+2 x C). A
    classification token is prepended to the input sequence, where the transformer will try to generate the output

    This module also offers to record the predicted score, confidence score and which slice they are deduced. The
    playback are stored in the format:
        [(torch.Tensor([prediction, confidence, slice_index]),  # data 1
         (torch.Tensor([prediction, confidence, slice_index]),  # data 2
         ...]

    """
    def __init__(self, in_ch, embed_ch=2048, out_ch=2, record=False, dropout=0.2):
        super(Transformer_rater, self).__init__()

        # Note that batch_first is not set to `True` here because Transformer Encoder doesn't work like that
        trans_encoder_layer = TransformerEncoderLayerWithAttn(d_model=in_ch, nhead=32, dim_feedforward=embed_ch,
                                                              dropout=dropout, need_weights=record)
        self.embedding = nn.TransformerEncoder(trans_encoder_layer, num_layers=20)

        # Input layer norm
        self.in_layer = nn.LayerNorm(in_ch)

        # position encoding
        self.pos_encoder = PositionalEncoding(d_model=in_ch, max_len=5000, dropout=0)

        # Learnable classification and confidence token
        self.cls_token = nn.Parameter(torch.rand(1, 1, in_ch, dtype=torch.float))
        self.conf_token = nn.Parameter(torch.rand(1, 1, in_ch, dtype=torch.float))

        # Final dropout before output layer
        self.dropout = nn.Dropout(p=dropout)

        # Output layer
        #! Note that the creation order must be like this because solver checks the last output linear module
        self.conf_out = nn.Linear(out_ch, 1, bias=False)
        self.out_fc = nn.Sequential(
            nn.LayerNorm(embed_ch, elementwise_affine=True),
            nn.Linear(embed_ch, out_ch, bias=True)
        )

        # for playback
        self.play_back = []

        # other settings
        self._RECORD_ON = record
        self.register_buffer('_mode', torch.IntTensor([1])) # let it save the state too
        self.register_buffer('_embed_ch', torch.IntTensor([embed_ch]))

        # self.init() # initialization
        # if os.getenv('CUBLAS_WORKSPACE_CONFIG') not in [":16:8", ":4096:2"]:
        #     raise AttributeError("You are invoking LSTM without properly setting the environment CUBLAS_WORKSPACE_CONFIG"
        #                          ", which might result in non-deterministic behavior of LSTM. See "
        #                          "https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html#torch.nn.LSTM for more.")

    @property
    def RECORD_ON(self):
        return self._RECORD_ON

    @RECORD_ON.setter
    def RECORD_ON(self, r):
        self._RECORD_ON = r
        for name, layers in self.embedding.named_modules():
            if isinstance(layers, TransformerEncoderLayerWithAttn):
                layers.need_weights = r

    def _initalization(self):
        r"""Initialize network"""
        def init_weights(m):
            if isinstance(m, nn.Linear) or isinstance(m, nn.Embedding):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
        self.apply(init_weights)

    def forward(self, *args):
        # Note that pretrain stage (mode = 0) this shouldn't be invoked.
        if int(self._mode) in (-1, 1, 2, 3, 4, 5):
            return self.forward_(*args)
        else:
            raise ValueError("Invalid Transformer_rater mode; must be one of (-1, 1, 2, 3, 4, 5).")

    def forward_(self, x: torch.Tensor, topslices: torch.Tensor) -> torch.Tensor:
        r"""

        Args:
            x (torch.Tensor): Input tensor. Dimensions are (Batch size, Slice, Channels).
            topslices (torch.Tensor): Vector that indicate the top slice for mask creation

        """
        # required input size: (B x S x C)
        max_slice = x.shape[1]
        batch_size = x.shape[0]

        # * Create mask for zero paddings (1 means ignored), +2 because of cls_token & conf token
        # note that for some reason, transformer wants (b s) instead of (s b) despite note setting batch first
        src_key_padding_mask = torch.zeros(batch_size, max_slice+2, dtype=bool)
        for i, top in enumerate(topslices):
            top_idx = max(2, int(top))
            src_key_padding_mask[i, top_idx:].fill_(True)
        src_key_padding_mask = src_key_padding_mask.to(x.device)

        # Input layer norm after encoder
        x = self.in_layer(x)

        # Transformer batch_first was not set to True, so we have to permute it
        x = rearrange(x, 'b s c -> s b c')
        cls = rearrange(self.cls_token , 'b s c -> s b c').expand([1, batch_size, -1])
        conf= rearrange(self.conf_token, 'b s c -> s b c').expand([1, batch_size, -1])


        # Now prepend the cls token (S x B x C)
        x = torch.cat([cls, conf, x], dim=0)

        # Perform pos-embedding
        x = self.pos_encoder(x)

        # * Get playback
        # input (B x C x S), but pos_encoding request [S, B, C]
        if self._RECORD_ON:
            embed= self.embedding(x, src_key_padding_mask=src_key_padding_mask)
            attn = {}
            # for each transformer layer
            for name, m in self.embedding.named_modules():
                # read self attention if it is a transformer layer
                if isinstance(m, TransformerEncoderLayerWithAttn):
                    attn[name] = m.attn_playback.pop().cpu()
            self.play_back.append(attn)
        else:
            embed = self.embedding(x, src_key_padding_mask=src_key_padding_mask)
        # embeded: (S, B, C) -> (B, S, C)
        embed = self.out_fc(rearrange(embed, 's b c -> b s c'))
        return embed

    def clean_playback(self):
        for l in self.embedding.layers:
            try:
                l.clean_playback()
            except:
                pass
        self.play_back.clear()

    def get_playback(self):
        return self.play_back

    def get_prediction_from_output(self, x: torch.Tensor) -> torch.Tensor:
        r"""This is a function for getting the results from the classification token

        Args:
            x (torch.Tensor): Input tensor. Dimensions are (B x S x C).
        """
        return x[:, 0]

    def get_confidence_from_output(self, x: torch.Tensor) -> torch.Tensor:
        r"""This is a function for getting the results from the confidence token. This returns two values, one is
        the weight for CNN results, the other is the weight for RNN results.

        .. note::
           This function does not add Sigmoid to the output, and you should do it yourselves. It is also recommended
           that you should add clipping to confine the range of the weights.

        Args:
            x (torch.Tensor): Expected dimension is (B x S x C)
        """
        return self.conf_out(x[:, 1])


class TransformerEncoderLayerWithAttn(nn.TransformerEncoderLayer):
    def __init__(self, *args,  need_weights = False, **kwargs):
        super(TransformerEncoderLayerWithAttn, self).__init__(*args,**kwargs)
        self._need_weights = need_weights
        self.attn_playback = []

    def forward(self, src, src_mask=None, src_key_padding_mask=None, **kwargs):
        """Processes the input tensor through the transformer module with optional masking.

        This method applies a sequence of transformations to the input tensor `src`,
        supporting optional attention and padding masks. It is designed to handle
        various configurations, including whether to normalize first and whether to
        return attention weights, which is a significant customization over the
        standard transformer implementation.

        Args:
            src (Tensor):
                The input tensor to be transformed, typically of shape `(sequence_length, batch_size,
                embedding_dim)`.
            src_mask (Tensor, optional):
                A mask to apply to the source sequence, typically used to prevent attention to certain positions.
            src_key_padding_mask (Tensor, optional):
                A mask indicating padding positions in the source sequence. This is processed to ensure it matches
                the expected data type and shape.
            **kwargs:
                Additional keyword arguments for further customization, if needed.

        Returns:
            Tensor:
                The transformed output tensor, with the same shape as `src`.

        Raises:
            ArithmeticError:
                If attention weights are requested and gradient computation is enabled, as attention is only
                returned during inference.

        Notes:
            - This implementation supports conditional normalization (`norm_first`) and optional attention
              weight retrieval, providing flexibility over the standard transformer.
            - Attention weights are stored for playback if `need_weights` is True, allowing post-processing
            analysis.
            - Custom handling of masks ensures compatibility with input data types and shapes.
        """
        # Create the mask and convert it to correct type
        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask,
            mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(src_mask),
            other_name="src_mask",
            target_type=src.dtype
        )

        x = src
        # If True, also return the attention weights
        if self.need_weights:
            # Check if grad is requried
            if x.requires_grad:
                raise ArithmeticError("Attention is returned for inference only")
            if self.norm_first:
                _x, attn = self._sa_block(self.norm1(x), src_mask, src_key_padding_mask, need_weights=True)
                x = x + _x
                x = x + self._ff_block(self.norm2(x))
            else:
                _x, attn = self._sa_block(x, src_mask, src_key_padding_mask, need_weights=True)
                x = self.norm1(x + _x)
                x = self.norm2(x + self._ff_block(x))

            self.attn_playback.append(attn.cpu())
            return x
        else:
            if self.norm_first:
                x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask)
                x = x + self._ff_block(self.norm2(x))
            else:
                x = self.norm1(x + self._sa_block(x, src_mask, src_key_padding_mask))
                x = self.norm2(x + self._ff_block(x))
            return x

    # self-attention block adding attention
    def _sa_block(self, x: torch.Tensor,
                  attn_mask: Optional[torch.Tensor], key_padding_mask: Optional[torch.Tensor],
                  need_weights: Optional[bool] = False) -> torch.Tensor:
        if need_weights:
            x, attn = self.self_attn(x, x, x,
                               attn_mask=attn_mask,
                               key_padding_mask=key_padding_mask,
                               need_weights=True)
            return x, attn
        else:
            x = self.self_attn(x, x, x,
                               attn_mask=attn_mask,
                               key_padding_mask=key_padding_mask,
                               need_weights=False)[0]
            return self.dropout1(x)

    def clean_playback(self):
        self.attn_playback.clear()

    @staticmethod
    def sa_from_playback(playback: torch.Tensor, in_tensor: Union[torch.Size,torch.Tensor],
                         grid_size: dict) -> tio.ScalarImage:
        """Reshape and interpolate playback data for prediction and confidence.

        This function rearranges and resizes playback data to match the input tensor size,
        preparing it for further processing as TorchIO images.

        Args:
            playback (torch.Tensor):
                The playback data containing prediction and confidence information. Should be
                obtained from :class:`rAIdiologist_Transformer` instance.
            in_tensor (torch.Tensor):
                The input tensor to match the size for interpolation.
            grid_size (dict):
                The grid size used for rearranging the playback data. This should contain the
                number or columns, rows and slice, put in key 'w', 'h', and 'z', of the axial
                view. You should reference the 'grid_size' option when you create the network.

        Returns:
            tio.ScalarImage: A TorchIO ScalarImage containing the resized prediction data.
        """
        # 0-th token is the prediction, 2-nd + tokens are image information tokens
        # Follow the device of the input tensor (previously hard-coded to CUDA). When only a shape is given,
        # keep the legacy behavior of using CUDA if available, otherwise stay on CPU.
        if isinstance(in_tensor, torch.Tensor):
            device = in_tensor.device
        else:
            device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        pred_tokens = playback[:, :, 0, 2:].to(device)
        # 1-st token is the confidence token
        conf_tokens = playback[:, :, 1, 2:].to(device)

        if grid_size.get('views', 1) == 2:
            # Dual-view layout from :class:`rAIdiologist_Transformer` (per slice: view0 cells, view1 cells)
            sa_for_prediction = TransformerEncoderLayerWithAttn._two_view_to_canvas(
                pred_tokens, grid_size['h'], grid_size['w'], grid_size['s'])
            sa_for_confidence = TransformerEncoderLayerWithAttn._two_view_to_canvas(
                conf_tokens, grid_size['h'], grid_size['w'], grid_size['s'])
        else:
            sa_for_prediction = rearrange(
                pred_tokens, 'b c (s w h) -> b c h w s', h=grid_size['h'], w=grid_size['w'], s=grid_size['s'])
            sa_for_confidence = rearrange(
                conf_tokens, 'b c (s w h) -> b c h w s', h=grid_size['h'], w=grid_size['w'], s=grid_size['s'])

        if isinstance(in_tensor, torch.Tensor):
            in_tensor = in_tensor.shape
        elif not isinstance(in_tensor, (tuple, torch.Size, list)):
            raise RuntimeError(f"In correct type {type(in_tensor) = }. Expect torch.Tensor or shape")

        # Interpolate reshaped playback data to match input tensor size (in-plane H x W, slices = grid_size['s'])
        align = grid_size.get('views', 1) == 2
        sa_for_prediction_resized = F.interpolate(
            sa_for_prediction, size=(in_tensor[-3], in_tensor[-2], grid_size['s']),
            mode='trilinear', align_corners=align
        ).float()

        sa_for_confidence_resized = F.interpolate(
            sa_for_confidence, size=(in_tensor[-3], in_tensor[-2], grid_size['s']),
            mode='trilinear', align_corners=align
        ).float()

        # Create TorchIO images for input, prediction, and confidence. Normalize them to range 0-1000
        pred_max = sa_for_prediction_resized.max()
        pred_norm = (sa_for_prediction_resized / pred_max * 1000) if float(pred_max) > 0 else torch.zeros_like(sa_for_prediction_resized)
        conf_max = sa_for_confidence_resized.max()
        conf_norm = (sa_for_confidence_resized / conf_max * 1000) if float(conf_max) > 0 else torch.zeros_like(sa_for_confidence_resized)
        resized_sa_pred = tio.ScalarImage(
            tensor=pred_norm.type(torch.int16).squeeze().cpu()
        )
        resized_sa_conf = tio.ScalarImage(
            tensor=conf_norm.type(torch.int16).squeeze().cpu()
        )
        return resized_sa_pred, resized_sa_conf

    @staticmethod
    def _two_view_to_canvas(tokens: torch.Tensor, h: int, w: int, s: int) -> torch.Tensor:
        r"""Place dual-view SA tokens on a finer ``(2h+1) x (2w+1)`` canvas.

        Tokens are ``(B x C x (s v w h))`` with ``v`` = 2 views. View 0 cell ``(i, j)`` goes to canvas ``(2i+1, 2j+1)``
        and view 1 cell ``(i, j)`` goes to ``(2i+2, 2j+2)``. The largest index is ``2h`` (``2w``) for any grid size, so
        nothing overflows (the previous 16x16 idea overflowed at h=7). Canvas cells that neither view hits are filled
        with the mean of populated cells in their 3x3 neighbourhood (same approach for all slices). Returns
        ``(B x C x (2h+1) x (2w+1) x s)``.
        """
        v = rearrange(tokens, 'b c (s v w h) -> b c v h w s', v=2, h=h, w=w, s=s)
        B, C = v.shape[0], v.shape[1]
        Hc, Wc = 2 * h + 1, 2 * w + 1
        canvas = v.new_zeros(B, C, Hc, Wc, s)
        canvas[:, :, 1::2, 1::2] = v[:, :, 0]
        canvas[:, :, 0:-1:2, 0:-1:2] = v[:, :, 1]

        mask = torch.zeros(1, 1, Hc, Wc, dtype=v.dtype, device=v.device)
        mask[..., 1::2, 1::2] = 1
        mask[..., 0:-1:2, 0:-1:2] = 1

        # Treat slices as batch for 2D neighbourhood filling
        flat = canvas.permute(0, 1, 4, 2, 3).reshape(-1, 1, Hc, Wc)
        num = F.avg_pool2d(flat * mask, kernel_size=3, stride=1, padding=1, count_include_pad=True)
        den = F.avg_pool2d(mask, kernel_size=3, stride=1, padding=1, count_include_pad=True)
        filled = torch.where(mask.bool(), flat, num / den.clamp_min(1e-12))
        return filled.reshape(B, C, s, Hc, Wc).permute(0, 1, 3, 4, 2)

    @staticmethod
    def shift_inplane_replicate(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
        r"""Translate ``(B x C x H x W x S)`` in-plane by ``(dy, dx)`` using replicate edge padding.

        Positive ``dy`` shifts image content downward (``out[:, :, dy:, :] = x[:, :, :-dy, :]``) and pads
        the top border by replicating row ``0``; negative ``dy`` shifts upward and replicates row ``-1``.
        Replicate padding avoids artificial zero-step edges on Nyul-normalised volumes. ``S`` is untouched.
        """
        _, _, H, W, _ = x.shape
        out = x
        if dy > 0:
            dy_c = min(dy, H - 1)
            pad = out[:, :, :1, :, :].expand(-1, -1, dy_c, -1, -1)
            out = torch.cat([pad, out[:, :, : H - dy_c, :, :]], dim=2)
        elif dy < 0:
            k = min(-dy, H - 1)
            pad = out[:, :, -1:, :, :].expand(-1, -1, k, -1, -1)
            out = torch.cat([out[:, :, k:, :, :], pad], dim=2)
        if dx > 0:
            dx_c = min(dx, W - 1)
            pad = out[:, :, :, :1, :].expand(-1, -1, -1, dx_c, -1)
            out = torch.cat([pad, out[:, :, :, : W - dx_c, :]], dim=3)
        elif dx < 0:
            k = min(-dx, W - 1)
            pad = out[:, :, :, -1:, :].expand(-1, -1, -1, k, -1)
            out = torch.cat([out[:, :, :, k:, :], pad], dim=3)
        return out

    @staticmethod
    def adaptive_pool_centers(n_in: int, n_out: int, img_size: int) -> np.ndarray:
        r"""Exact receptive-field center coordinates (in ``[0, img_size]`` pixels) for PyTorch
        ``AdaptiveMaxPool(n_in -> n_out)``.

        For ``SWRAN_Block`` on ``320x320`` (5 stride-2 pools -> ``n_in=10``, ``n_out=8``), returns
        ``[32, 64, 96, 128, 192, 224, 256, 288]`` rather than uniform ``[20..300]``.
        """
        n_in = max(1, int(n_in))
        n_out = max(1, int(n_out))
        stride = float(img_size) / float(n_in)
        centers = []
        for i in range(n_out):
            a = math.floor(i * n_in / n_out)
            b = math.ceil((i + 1) * n_in / n_out)
            centers.append(0.5 * (a + b) * stride)
        return np.asarray(centers, dtype=np.float32)

    @staticmethod
    def _resample_exact_rf(
        sa_coarse: torch.Tensor,
        y_centers: np.ndarray,
        x_centers: np.ndarray,
        H: int,
        W: int,
    ) -> torch.Tensor:
        r"""Separable exact piecewise-linear resampling of ``(1, L, h, w, S)`` onto ``(L, H, W, S)``."""
        _, L, h, w, S = sa_coarse.shape
        dev = sa_coarse.device
        py = np.arange(H, dtype=np.float32) + 0.5
        px = np.arange(W, dtype=np.float32) + 0.5
        uy = np.interp(py, y_centers, np.arange(h, dtype=np.float32))
        ux = np.interp(px, x_centers, np.arange(w, dtype=np.float32))
        gy = torch.from_numpy((2.0 * uy / max(1, h - 1) - 1.0).astype(np.float32)).to(dev)
        gx = torch.from_numpy((2.0 * ux / max(1, w - 1) - 1.0).astype(np.float32)).to(dev)
        yy, xx = torch.meshgrid(gy, gx, indexing='ij')
        grid = torch.stack([xx, yy], dim=-1).unsqueeze(0)  # (1, H, W, 2)

        flat = sa_coarse[0].permute(0, 3, 1, 2).reshape(L * S, 1, h, w).float()
        up = F.grid_sample(
            flat,
            grid.expand(L * S, -1, -1, -1),
            mode='bilinear',
            padding_mode='border',
            align_corners=True,
        )
        return up.reshape(L, S, H, W).permute(0, 2, 3, 1)

    @staticmethod
    def sa_from_shifted_playbacks(
        playbacks_and_shifts: Sequence[Tuple[torch.Tensor, Tuple[int, int]]],
        in_tensor: Union[torch.Size, torch.Tensor],
        grid_size: dict,
        *,
        cnn_stride: int = 32,
    ) -> Tuple[tio.ScalarImage, tio.ScalarImage]:
        r"""Fuse multiple independent single-view shifted playbacks onto ``(H, W, S)`` using exact RF coordinates.

        Each item in ``playbacks_and_shifts`` is ``(playback, (dy, dx))`` where ``playback`` was recorded from
        a single-view pass on ``shift_inplane_replicate(x, dy, dx)``. Each pass is resampled onto ``(H, W)`` at
        its true ``AdaptiveMaxPool`` receptive-field centers ``v0_centers - shift`` and averaged across shifts.
        """
        if not playbacks_and_shifts:
            raise ValueError("playbacks_and_shifts must be non-empty")

        if isinstance(in_tensor, torch.Tensor):
            device = in_tensor.device
            shape = in_tensor.shape
        elif isinstance(in_tensor, (tuple, torch.Size, list)):
            device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
            shape = in_tensor
        else:
            raise RuntimeError(f"Incorrect type {type(in_tensor) = }. Expect torch.Tensor or shape")

        H, W = int(shape[-3]), int(shape[-2])
        h, w, s = int(grid_size['h']), int(grid_size['w']), int(grid_size['s'])
        n_in_h = max(1, H // max(1, int(cnn_stride)))
        n_in_w = max(1, W // max(1, int(cnn_stride)))
        base_y = TransformerEncoderLayerWithAttn.adaptive_pool_centers(n_in_h, h, H)
        base_x = TransformerEncoderLayerWithAttn.adaptive_pool_centers(n_in_w, w, W)

        pred_acc: Optional[torch.Tensor] = None
        conf_acc: Optional[torch.Tensor] = None
        for playback, (dy, dx) in playbacks_and_shifts:
            pb = playback.to(device)
            pred_coarse = rearrange(pb[:, :, 0, 2:], 'b c (s w h) -> b c h w s', h=h, w=w, s=s)
            conf_coarse = rearrange(pb[:, :, 1, 2:], 'b c (s w h) -> b c h w s', h=h, w=w, s=s)
            pred_up = TransformerEncoderLayerWithAttn._resample_exact_rf(
                pred_coarse, base_y - float(dy), base_x - float(dx), H, W
            )
            conf_up = TransformerEncoderLayerWithAttn._resample_exact_rf(
                conf_coarse, base_y - float(dy), base_x - float(dx), H, W
            )
            pred_acc = pred_up if pred_acc is None else (pred_acc + pred_up)
            conf_acc = conf_up if conf_acc is None else (conf_acc + conf_up)

        n_passes = float(len(playbacks_and_shifts))
        pred_acc = pred_acc / n_passes
        conf_acc = conf_acc / n_passes

        pred_max = pred_acc.max()
        pred_norm = (pred_acc / pred_max * 1000.0) if float(pred_max) > 0 else torch.zeros_like(pred_acc)
        conf_max = conf_acc.max()
        conf_norm = (conf_acc / conf_max * 1000.0) if float(conf_max) > 0 else torch.zeros_like(conf_acc)
        resized_sa_pred = tio.ScalarImage(tensor=pred_norm.type(torch.int16).cpu())
        resized_sa_conf = tio.ScalarImage(tensor=conf_norm.type(torch.int16).cpu())
        return resized_sa_pred, resized_sa_conf

    @staticmethod
    def flip_lr_volume(x: torch.Tensor) -> torch.Tensor:
        r"""Flip a canonical RAS+ ``(B, C, H, W, S)`` volume along patient left-right axis ``H`` (``dim=2``)."""
        if x.dim() != 5:
            raise ValueError(f"Expected 5D (B, C, H, W, S) tensor for L<->R flip, got shape {tuple(x.shape)}")
        return torch.flip(x, dims=[2])

    @staticmethod
    def merge_lr_attention(
        attn_ori: Union[tio.ScalarImage, torch.Tensor, np.ndarray],
        attn_mir: Union[tio.ScalarImage, torch.Tensor, np.ndarray],
    ) -> tio.ScalarImage:
        r"""Align a mirrored ``(L, H, W, S)`` attention map back to original patient L<->R orientation,
        average 50/50 with ``attn_ori``, and rescale to ``int16`` in ``[0, 1000]``."""
        t_ori = attn_ori.data if isinstance(attn_ori, tio.ScalarImage) else torch.as_tensor(attn_ori)
        t_mir = attn_mir.data if isinstance(attn_mir, tio.ScalarImage) else torch.as_tensor(attn_mir)
        t_ori = t_ori.detach().float().cpu()
        t_mir = torch.flip(t_mir.detach().float().cpu(), dims=[1])
        merged = 0.5 * (t_ori + t_mir)
        max_val = float(merged.max()) if merged.numel() > 0 else 0.0
        if max_val > 0.0:
            merged = torch.round(merged / max_val * 1000.0)
        else:
            merged = torch.zeros_like(merged)
        return tio.ScalarImage(tensor=merged.clamp(0.0, 1000.0).type(torch.int16))
