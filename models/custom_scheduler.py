from vllm.core.scheduler import Scheduler, SchedulerOutputs
from vllm.logger import init_logger
from vllm.sequence import SequenceStatus
from .spec_stopchecker import is_finished_stopped_with_stop
from .numbers import SPEC_BEAM_CANDIDATE_PRIORITY, WAITING_DEFAULT_PRIORITY

logger = init_logger(__name__)

class CustomScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        logger.info("Using CustomScheduler")
        super().__init__(*args, **kwargs)
        logger.info("CustomScheduler initialized with config: %s", self.scheduler_config)
    
    def schedule(self):
        aborted_seq_groups = []
        for state_queue in [self.waiting, self.swapped]:
            for sg in state_queue:
                if is_finished_stopped_with_stop(sg.first_seq):
                    aborted_seq_groups.append(sg)
        for sg in aborted_seq_groups:
            logger.info(f"Freeing sequence {sg.first_seq.seq_id} from the waiting queue")
            sg.first_seq.status = SequenceStatus.FINISHED_STOPPED
            self.abort_seq_group(sg.request_id)
            self.free_seq(sg.first_seq)
            self._finished_requests_ids.append(sg.request_id)
        return super().schedule()