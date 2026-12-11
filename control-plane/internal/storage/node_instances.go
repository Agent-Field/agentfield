package storage

import (
	"context"
	"errors"

	"gorm.io/gorm"
	"gorm.io/gorm/clause"
)

// NodeInstancePoolModel stores boot leases and build ownership independently of
// the logical node's version/capability registration. One control plane owns it.
type NodeInstancePoolModel struct {
	NodeID string `gorm:"primaryKey;column:node_id"`
	State  string `gorm:"type:text;not null"`
}

func (NodeInstancePoolModel) TableName() string { return "node_instance_pools" }
func (ls *LocalStorage) LoadNodeInstancePools(ctx context.Context) (map[string]string, error) {
	db, err := ls.gormWithContext(ctx)
	if err != nil {
		return nil, err
	}
	var rows []NodeInstancePoolModel
	if err := db.Find(&rows).Error; err != nil && !errors.Is(err, gorm.ErrRecordNotFound) {
		return nil, err
	}
	out := map[string]string{}
	for _, r := range rows {
		out[r.NodeID] = r.State
	}
	return out, nil
}
func (ls *LocalStorage) SaveNodeInstancePool(ctx context.Context, node, state string) error {
	db, err := ls.gormWithContext(ctx)
	if err != nil {
		return err
	}
	return db.Clauses(clause.OnConflict{Columns: []clause.Column{{Name: "node_id"}}, DoUpdates: clause.AssignmentColumns([]string{"state"})}).Create(&NodeInstancePoolModel{NodeID: node, State: state}).Error
}

// NodeInstanceExecutionStatuses reconciles load without reading potentially
// large input/result payloads, using bounded queries on either SQL backend.
func (ls *LocalStorage) NodeInstanceExecutionStatuses(ctx context.Context, ids []string) (map[string]string, error) {
	db, err := ls.gormWithContext(ctx)
	if err != nil {
		return nil, err
	}
	out := make(map[string]string, len(ids))
	for len(ids) > 0 {
		n := len(ids)
		if n > 512 {
			n = 512
		}
		var rows []struct {
			ExecutionID string
			Status      string
		}
		if err := db.Model(&ExecutionRecordModel{}).Select("execution_id, status").Where("execution_id IN ?", ids[:n]).Find(&rows).Error; err != nil {
			return nil, err
		}
		for _, r := range rows {
			out[r.ExecutionID] = r.Status
		}
		ids = ids[n:]
	}
	return out, nil
}
