pub const slack: u32 = 2048;

pub fn rows(window: u32) u32 {
    return if (window > 0) window + slack else 0;
}

pub const drop_align: u32 = 32;
pub const tail_slack: u32 = 32;

pub fn tailRows(window: u32) u32 {
    return if (window > 0) window + tail_slack + drop_align else 0;
}
