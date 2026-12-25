//! What the device says about its own work, some time later: how many samples a group of draws left in their targets, when it
//! reached a place in a recording.

use super::{Commands, Gpu, err};
use ash::vk;
use parking_lot::Mutex;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Query {
    /// Samples that passed every test between its beginning and its end.
    Samples,
    /// The device's clock, in its own units (`Caps::timestamps_ns`).
    Time,
    /// How small a tree can become (`Commands::ask_size`); only with `Caps::rays`.
    Size,
}

const COUNT: u32 = 8192;

pub(crate) struct Queries {
    pools: [vk::QueryPool; 3],
    /// Those longest out of use are taken first.
    free: Mutex<[VecDeque<u32>; 3]>,
}

impl Queries {
    pub fn new(dev: &ash::Device, rays: bool) -> Result<Queries, String> {
        let make = |ty| err("queries", unsafe { dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(ty).query_count(COUNT), None) });
        let sizes = if rays { make(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)? } else { vk::QueryPool::null() };
        let pools = [make(vk::QueryType::OCCLUSION)?, make(vk::QueryType::TIMESTAMP)?, sizes];
        for p in pools.into_iter().filter(|p| *p != vk::QueryPool::null()) {
            // SAFETY: new pools, unused.
            unsafe { dev.reset_query_pool(p, 0, COUNT) };
        }
        Ok(Queries { pools, free: Mutex::new([(0..COUNT).collect(), (0..COUNT).collect(), (0..if rays { COUNT } else { 0 }).collect()]) })
    }
    pub fn pool(&self, q: Query) -> vk::QueryPool {
        self.pools[q as usize]
    }
}

impl Gpu {
    /// A question to put into one recording. None: too many are open.
    pub fn query(&self, q: Query) -> Option<u32> {
        let at = self.queries.free.lock()[q as usize].pop_front()?;
        // SAFETY: nobody holds this one; its last answer has been read.
        unsafe { self.dev.reset_query_pool(self.queries.pools[q as usize], at, 1) };
        Some(at)
    }

    /// Its answer, once the device has got there; the question is over then.
    pub fn answer(&self, q: Query, at: u32) -> Option<u64> {
        let mut v = [0u64; 1];
        // SAFETY: plain query; `at` came from `query`.
        unsafe { self.dev.get_query_pool_results(self.queries.pools[q as usize], at, &mut v, vk::QueryResultFlags::TYPE_64) }.ok()?;
        self.queries.free.lock()[q as usize].push_back(at);
        Some(v[0])
    }
}

impl Gpu {
    /// A question that was never put into a recording.
    pub fn forget(&self, q: Query, at: u32) {
        self.queries.free.lock()[q as usize].push_back(at);
    }
}

impl Commands {
    /// Starts or ends counting samples. Not within a pass.
    pub fn count_samples(&mut self, at: u32, start: bool) {
        let (d, pool) = (&self.gpu().dev, self.gpu().queries.pools[0]);
        let exact = if self.gpu().caps.exact_samples { vk::QueryControlFlags::PRECISE } else { vk::QueryControlFlags::empty() };
        // SAFETY: recording.
        unsafe {
            if start {
                d.cmd_begin_query(self.raw(), pool, at, exact);
            } else {
                d.cmd_end_query(self.raw(), pool, at);
            }
        }
    }

    /// The same in a recording that may run again: the question is begun anew each time (`reset_time`, before it, outside a pass), and has the answer of the last run.
    pub fn note_time_again(&mut self, at: u32) {
        // SAFETY: recording.
        unsafe { self.gpu().dev.cmd_write_timestamp2(self.raw(), vk::PipelineStageFlags2::ALL_COMMANDS, self.gpu().queries.pools[1], at) };
    }
    pub fn reset_time(&mut self, at: u32) {
        // SAFETY: recording, outside a pass.
        unsafe { self.gpu().dev.cmd_reset_query_pool(self.raw(), self.gpu().queries.pools[1], at, 1) };
    }

    /// Notes when the device has finished all that comes before. A recording that does can't be submitted more than once: the question
    /// takes one answer.
    pub fn note_time(&mut self, at: u32) {
        if let Some(r) = self.r.as_mut() {
            r.again = false;
        }
        // SAFETY: recording.
        unsafe { self.gpu().dev.cmd_write_timestamp2(self.raw(), vk::PipelineStageFlags2::ALL_COMMANDS, self.gpu().queries.pools[1], at) };
    }
}
