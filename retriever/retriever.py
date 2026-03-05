import torch
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image
from tqdm import tqdm
import json
import os
from pathlib import Path

from utils.utils import ensure_pil
from .trainer import LitLongSigLIP
from .model.processor import LongSigLIPProcessor


class Retriever:
    def __init__(self, ckpt_path: str, max_text_len, model_id, device: str):
        self.ckpt_path = ckpt_path
        self.max_text_len = max_text_len
        self.model_id = model_id
        self.device = device
        self.model = None
        self.processor = None
        
        self.load_model()


    # ---------- public API --------------------------------------------------
    def load_model(self):
        # Load model and processor
        print(f"Loading model from {self.ckpt_path} ...")
        pl_model = LitLongSigLIP.load_from_checkpoint(self.ckpt_path).to(self.device)
        model = pl_model.model # plain nn.Module
        #model.eval()
        
        processor = LongSigLIPProcessor(
            model_id=self.model_id,
            max_text=self.max_text_len,
        )
        self.model = model.to(self.device)
        self.processor = processor
        print("Model loaded.")


    def encode_doc(
        self,
        images: List[Image.Image],
        texts: Optional[List[str]] = None,
        res_path: str = "sdk/retriever/embeddings",
        batch_size: int = 8,
    ):
        """
        Encode pages (image ± text) in batches and store:
            embeddings.npy   -> np.ndarray [N, D]
            index.json       -> List[int]  page-ids in same order
        """
        os.makedirs(res_path, exist_ok=True)

        # Encode and save embeddings
        img_emb = []
        text_emb = []
        for i in tqdm(range(0, len(images), batch_size), desc=f"Encoding"):
            batch_images = images[i : i + batch_size]
            batch_texts = texts[i : i + batch_size]
            with torch.no_grad():
                batch_results = self.processor.process_img_text(
                    images=batch_images,
                    extracted_texts=batch_texts,
                )
                # Encode images and texts
                z_i, z_t = self.model.encode_img_text(
                    pixel_values     = batch_results["pixel_values"].to(self.device),
                    input_ids_t      = batch_results["input_ids_t"].to(self.device),
                    attention_mask_t = batch_results["attention_mask_t"].to(self.device),
                )

                img_emb.append(z_i.cpu())
                text_emb.append(z_t.cpu())
        
        # Concatenate all batches
        img_emb = torch.cat(img_emb, dim=0) # [N, D]
        text_emb = torch.cat(text_emb, dim=0)
        
        # Save embeddings
        torch.save(img_emb, os.path.join(res_path, "images.pt"))
        torch.save(text_emb, os.path.join(res_path, "texts.pt"))
        print(f"Saved embeddings to {res_path}")



    def encode_query(self, query: str) -> np.ndarray:
        """Return pooled + L2-norm query vector shape [D]."""
        with torch.no_grad():
            inputs = self.processor.process_queries([query])
            z_q = self.model.encode_query(
                     input_ids_q=inputs["input_ids_q"].to(self.device),
                     attention_mask_q=inputs["attention_mask_q"].to(self.device)
                 ) # [1, D]
        return z_q



    def retrieve(
        self,
        doc_emb_dir: str,
        query: str,
        topk: int = 10,
        text_weight: float = 0.2,
    ) -> List[int]:
        """Load pre-computed document embeddings and return **page-ids** of top-k pages.
        """
        img_emb = torch.load(os.path.join(doc_emb_dir, "images.pt")).to(self.device)        # [N, D]
        text_emb = torch.load(os.path.join(doc_emb_dir, "texts.pt")).to(self.device)        # [N, D]

        q_vec = self.encode_query(query)  # [1, D]
        # Repeat query vector for batch computation
        q_vec = q_vec.repeat(img_emb.size(0), 1).to(self.device)  # [N, D]
        

        # Compute similarity
        s_iq = torch.einsum('bd,bd->b', img_emb, q_vec) # [N,]
        s_tq = torch.einsum('bd,bd->b', text_emb, q_vec) # [N,]
        # Weighted sum
        sim = (1 - text_weight) * s_iq + text_weight * s_tq  # [N,]

        # Get top-k indices according to similarity
        top_idx = torch.topk(sim, k=topk).indices.cpu().numpy().tolist()
        # Topk similarity scores: 
        top_scores = torch.topk(sim, k=topk).values.cpu().numpy().tolist()

        page_ids = [i + 1 for i in range(img_emb.size(0))]  # assuming page ids are 1, 2, 3, ...
        
        return [page_ids[i] for i in top_idx], top_scores        