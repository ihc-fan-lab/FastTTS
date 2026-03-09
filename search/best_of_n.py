#!/usr/bin/env python
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import time
from collections import defaultdict
from typing import List, Dict, Any

import numpy as np
from vllm import SamplingParams
import torch.cuda.nvtx as nvtx

from config import SearchConfig
from models.vllm_wrapper import GeneratorVLLMModelWrapper, VerifierVLLMModelWrapper
from search.beam import Beam
from search.utils import build_conversation, aggregate_scores

logger = logging.getLogger(__name__)


def _best_of_n_search(
    batch_of_prompts: List[str], 
    search_config: SearchConfig, 
    generator: GeneratorVLLMModelWrapper, 
    verifier: VerifierVLLMModelWrapper,
) -> List[Beam]:
    """Best of N search: generate N completions and select the best via verifier scoring."""
    
    sampling_params = SamplingParams(
        temperature=search_config.temperature,
        max_tokens=search_config.max_tokens,
        top_p=search_config.top_p,
        include_stop_str_in_output=True,
        n=search_config.n,
    )

    completed_beams: List[Beam] = []
    total_generator_latency_s = 0
    total_verifier_latency_s = 0
    n_generator_latency_s = 0
    n_verifier_latency_s = 0
    total_num_tokens = 0
    n_completion_tokens = 0
    extended_tokens_list = []
    
    tokenizer = generator.get_tokenizer()

    logger.info("Starting best_of_n search")
    
    for prompt_idx, prompt in enumerate(batch_of_prompts):
        conv = build_conversation(prompt, "", search_config.system_prompt)
        
        if hasattr(search_config, 'custom_chat_template') and search_config.custom_chat_template is not None:
            tokenizer.chat_template = search_config.custom_chat_template
        templated_conv = tokenizer.apply_chat_template(
            conv,
            add_generation_prompt=True,
            continue_final_message=False,
            tokenize=False,
        )
        
        start_time = time.time()
        nvtx.range_push("generate")
        llm_outputs = generator.generate([templated_conv], sampling_params=sampling_params)
        nvtx.range_pop()
        end_time = time.time()
        
        total_generator_latency_s += (end_time - start_time)
        
        for i, output in enumerate(llm_outputs[0].outputs):
            completion_text = output.text
            completion_tokens = len(output.token_ids)
            
            beam = Beam(
                prompt=prompt,
                index=i,
                current_text=completion_text,
                next_texts=[completion_text],
                lookahead_texts=[completion_text],
                pruned=False,
                completed=True,
                stop_reasons=[output.stop_reason or "EOS"],
                history=[completion_text],
                best_scores=[0.0],
                all_scores=[],
                previous_text=None,
                completion_tokens=completion_tokens,
                total_completion_tokens=completion_tokens,
                completion_time=total_generator_latency_s,
            )
            
            completed_beams.append(beam)
            total_num_tokens += completion_tokens
    
    if completed_beams:
        prompts = [beam.prompt for beam in completed_beams]
        completions = [[beam.current_text] for beam in completed_beams]
        
        verifier_time = time.time()
        scores = verifier.score(prompts, completions)
        verifier_time = time.time() - verifier_time
        total_verifier_latency_s += verifier_time
        
        for beam, score in zip(completed_beams, scores):
            beam.all_scores = score[0]
            beam.best_scores = [aggregate_scores(score[0], search_config.agg_strategy)]
        
        logger.info(f"Scored {len(completed_beams)} completions with verifier in {verifier_time:.2f}s")
    
    n_completion_tokens = total_num_tokens
    n_generator_latency_s = total_generator_latency_s
    
    if search_config.sort_completed:
        completed_beams = sorted(completed_beams, key=lambda b: b.completion_time)

    return completed_beams, total_generator_latency_s, total_verifier_latency_s, n_generator_latency_s, n_verifier_latency_s, total_num_tokens, n_completion_tokens, extended_tokens_list


def best_of_n_search(
    examples: Dict[str, Any], 
    search_config: SearchConfig, 
    generator: GeneratorVLLMModelWrapper, 
    verifier: VerifierVLLMModelWrapper, 
) -> Dict[str, Any]:
    """Best of N search for a batch of examples."""
    problems = examples["problem"]
    assert len(problems) == 1, "batch_of_prompts should be a list of length 1 for now"
    
    nvtx.range_push("Total")
    completed_beams, total_generator_latency_s, total_verifier_latency_s, n_generator_latency_s, n_verifier_latency_s, total_num_tokens, n_completion_tokens, extended_tokens_list = _best_of_n_search(problems, search_config, generator, verifier)
    nvtx.range_pop()

    grouped_results = defaultdict(list)
    for results in completed_beams:
        grouped_results[results.prompt].append(results)

    results = {
        "completions": [], 
        "pred": [], 
        "completion_tokens": [], 
        "scores": [], 
        "effective_num_tokens": [],
        "total_num_tokens": total_num_tokens,
        "n_completion_tokens": n_completion_tokens,
        "total_generator_latency_s": total_generator_latency_s,
        "total_verifier_latency_s": total_verifier_latency_s,
        "n_generator_latency_s": n_generator_latency_s,
        "n_verifier_latency_s": n_verifier_latency_s,
        "completion_time": [],
        "vllm_metrics": {},
        "vllm_metrics_summary": {},
        "extended_tokens_list": extended_tokens_list,
    }

    for p in problems:
        beams = grouped_results[p]
        completions = [b.current_text for b in beams]
        
        if beams and beams[0].all_scores:
            agg_scores = [
                aggregate_scores(b.all_scores, search_config.agg_strategy) for b in beams
            ]
            best_idx = np.argmax(agg_scores)
            pred = completions[best_idx]
            logger.info(f"Selected completion {best_idx} with score {agg_scores[best_idx]:.4f}")
        else:
            pred = completions[0]
            logger.info("No scores available, using first completion as fallback")
        
        results["pred"].append(pred)
        results["completions"].append(completions)
        results["scores"].append([b.all_scores for b in beams])
        results["completion_tokens"].append([b.completion_tokens for b in beams])
        results["completion_time"].append([b.completion_time for b in beams])
        results["effective_num_tokens"].append([b.total_completion_tokens for b in beams])

    return results
