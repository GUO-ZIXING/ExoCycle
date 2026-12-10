"""NBEATSx with Q in a separate Adam group and the native StepLR schedule."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'native'))
from weekly_nbeatsx import NBEATSxWeekly

class NBEATSxQabs(NBEATSxWeekly):
    expected_first_batch_hash = None

    def configure_optimizers(self):
        configured = super().configure_optimizers()
        opt = configured['optimizer']
        group = opt.param_groups[0]
        group['params'] = [p for p in group['params'] if p is not self.Q]
        opt.add_param_group({'params': [self.Q], 'lr': 1e-4})
        scheduler = configured['lr_scheduler']['scheduler']
        scheduler.base_lrs.append(1e-4)
        return configured

    def _create_windows(self, batch, step, w_idxs=None):
        result = super()._create_windows(batch, step, w_idxs)
        if step == 'train' and self.expected_first_batch_hash is not None:
            if self.first_batch_hash != self.expected_first_batch_hash:
                raise RuntimeError('NBEATSx first-batch pairing mismatch')
        return result
